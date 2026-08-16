"""测量路由召回率上限：gold 实体有多少比例落在 routed_context() 选中的句子里。

这个数字是大模型层召回率的天花板——没送到模型面前的实体，训练再好也找不出来。

为什么要拼接长文档：
    CLUENER dev 文本中位数 40 字、最长 50 字，routed_context 的兜底逻辑
    （一句风险句都没匹配上就给前 1200 字）会对每一条都触发，
    直接测得到的召回率恒为 100%，毫无意义。
    拼接成 5-25 句的文档才能暴露真实行为。
    代价：拼接文本不是自然篇章，所以这个数字是**下界估计**。

用法:
    python finetune/scripts/measure_routing_recall.py
    python finetune/scripts/measure_routing_recall.py --doc-sizes 1 10 20 --seed 7
"""
import argparse
import json
import random
import re
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.config import settings  # noqa: E402
from app.llm_adapter import RISK_PATTERN, routed_context  # noqa: E402

RAW_DIR = REPO_ROOT / "finetune" / "data" / "raw"
CLUENER_URL = "https://storage.googleapis.com/cluebenchmark/tasks/cluener_public.zip"

# 临时映射，等 docs/标注规范.md 定稿后以那份为准。
# 这里只关心"算不算 PII"，具体归到 ADDRESS 还是 LOCATION 不影响路由召回率。
PII_LABELS = {"name", "company", "organization", "government", "address", "scene"}
IGNORE_LABELS = {"position", "game", "book", "movie"}

SENT_SPLIT = re.compile(r".*?(?:[。！？!?\n]|$)", re.S)
TERMINATORS = "。！？!?\n"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--doc-sizes", type=int, nargs="+", default=[1, 5, 10, 15, 20, 25],
                   help="召回率随长度变化的扫描列表")
    p.add_argument("--analysis-size", type=int, default=20,
                   help="深度分析（按类型、分支归因、规则对照）使用的文档长度。"
                        "与 --doc-sizes 解耦：扫描列表怎么改都不影响这几张表。")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "finetune" / "data" / "interim")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────
# 数据准备
# ─────────────────────────────────────────────────────────────────────────
def ensure_cluener() -> Path:
    dev = RAW_DIR / "cluener_public" / "dev.json"
    if dev.exists():
        return dev
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "cluener_public.zip"
    print(f"下载 CLUENER2020 → {archive}")
    urllib.request.urlretrieve(CLUENER_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(RAW_DIR / "cluener_public")
    assert dev.exists(), f"解压后没找到 dev.json: {dev}"
    return dev


def load_samples(dev_path: Path) -> list[dict]:
    """读 CLUENER，把闭区间偏移转成半开区间。

    CLUENER 把 '彭小军' 标成 [0, 2]（闭区间，3 个字符），
    我们的 schema 是 [start, end) 半开区间。差一位不会报错，
    只会让所有指标一起变差——必须断言。
    """
    samples = []
    for line in dev_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = row["text"]
        ents = []
        for label, surfaces in row["label"].items():
            for surface, spans in surfaces.items():
                for start, end_inclusive in spans:
                    end = end_inclusive + 1          # 闭区间 → 半开区间
                    assert text[start:end] == surface, (
                        f"偏移转换失败: text[{start}:{end}]={text[start:end]!r} != {surface!r}")
                    ents.append({"start": start, "end": end, "text": surface, "label": label})
        samples.append({"text": text, "entities": ents})
    return samples


def build_documents(samples: list[dict], size: int, rng: random.Random) -> list[dict]:
    """把 size 条样本拼成一篇文档，gold 偏移同步平移。"""
    pool = samples[:]
    rng.shuffle(pool)
    docs = []
    for i in range(0, len(pool) - size + 1, size):
        parts, ents, offset = [], [], 0
        for s in pool[i:i + size]:
            piece = s["text"] if s["text"][-1] in TERMINATORS else s["text"] + "。"
            for e in s["entities"]:
                ents.append({**e, "start": e["start"] + offset, "end": e["end"] + offset})
            parts.append(piece)
            offset += len(piece)
        doc = "".join(parts)
        for e in ents:                                # 平移之后再断言一次
            assert doc[e["start"]:e["end"]] == e["text"], \
                f"平移后偏移对不上: {doc[e['start']:e['end']]!r} != {e['text']!r}"
        docs.append({"text": doc, "entities": ents})
    return docs


# ─────────────────────────────────────────────────────────────────────────
# 路由行为复刻（用于归因），并与真实函数交叉验证
# ─────────────────────────────────────────────────────────────────────────
def is_risky(sentence: str) -> tuple[bool, bool]:
    """返回 (关键词命中, 中英混排)。routed_context 第 49 行是这两个的 OR。"""
    keyword = bool(RISK_PATTERN.search(sentence))
    mixed = bool(re.search(r"[A-Za-z]", sentence) and re.search(r"[\u4e00-\u9fff]", sentence))
    return keyword, mixed


def routed_ranges(text: str) -> list[tuple[int, int]]:
    """解析 routed_context 的输出，拿到模型可见的字符区间。"""
    ranges = []
    for line in routed_context(text).splitlines():
        m = re.match(r"\[(\d+):(\d+)\] (.*)", line, re.S)
        assert m, f"routed_context 输出格式变了，解析失败: {line!r}"
        ranges.append((int(m.group(1)), int(m.group(2))))
    return ranges


def classify_sentences(text: str) -> list[dict]:
    """复刻 routed_context 的选句逻辑，用于给每个漏掉的实体归因。

    这里复制了上游逻辑，有随上游改动而失效的风险——
    所以下面用真实函数的输出做交叉断言。
    """
    out = []
    risky_rank = 0
    for m in SENT_SPLIT.finditer(text):
        if not m.group():
            continue
        keyword, mixed = is_risky(m.group())
        risky = keyword or mixed
        out.append({
            "start": m.start(), "end": m.end(),
            "keyword": keyword, "mixed": mixed, "risky": risky,
            "rank": risky_rank if risky else None,
        })
        if risky:
            risky_rank += 1
    return out


def evaluate(docs: list[dict]) -> dict:
    cap = settings.llm_max_routed_sentences
    stats = Counter()
    per_label = defaultdict(Counter)
    branch = Counter()          # 风险句是靠哪个分支入选的
    risky_ratio = []            # 每篇文档里风险句占比
    for doc in docs:
        text = doc["text"]
        visible = routed_ranges(text)
        sentences = classify_sentences(text)
        fallback = not any(s["risky"] for s in sentences)

        # 交叉验证：复刻逻辑选出的前 cap 句，应与真实函数的输出一致
        if not fallback:
            expected = [(s["start"], s["end"]) for s in sentences if s["risky"]][:cap]
            assert expected == visible, (
                f"复刻的选句逻辑与 routed_context 不一致，上游可能已改动。\n"
                f"  复刻: {expected[:3]}...\n  实际: {visible[:3]}...")

        if sentences:
            risky_ratio.append(sum(s["risky"] for s in sentences) / len(sentences))
        for s in sentences[:cap] if fallback else [x for x in sentences if x["risky"]][:cap]:
            if s["keyword"] and s["mixed"]:
                branch["两者都命中"] += 1
            elif s["keyword"]:
                branch["关键词命中"] += 1
            elif s["mixed"]:
                branch["仅因中英混排"] += 1

        for e in doc["entities"]:
            if e["label"] in IGNORE_LABELS:
                continue
            if e["label"] not in PII_LABELS:
                continue
            inside = any(s <= e["start"] and e["end"] <= t for s, t in visible)
            per_label[e["label"]]["total"] += 1
            if inside:
                stats["visible"] += 1
                per_label[e["label"]]["visible"] += 1
                stats["visible_fallback" if fallback else "visible_routed"] += 1
                continue
            stats["missed"] += 1
            host = next((s for s in sentences if s["start"] <= e["start"] < s["end"]), None)
            if host is None:
                stats["missed_unknown"] += 1
            elif not host["risky"]:
                stats["missed_no_keyword"] += 1
            else:
                stats["missed_truncated"] += 1      # 是风险句，但排在第 cap+1 句之后
    return {"stats": stats, "per_label": per_label, "branch": branch,
            "mean_risky_ratio": sum(risky_ratio) / max(1, len(risky_ratio))}


# ─────────────────────────────────────────────────────────────────────────
# 对照实验：换一种选句规则能到多少？代价是多少上下文？
# ─────────────────────────────────────────────────────────────────────────
def candidate_bearing_sentences(text: str, sentences: list[dict]) -> list[bool]:
    """标出哪些句子里含有前两层已经检出的候选 span。

    注意用的是 NER-LITE 正则降级层，不是真实 xlm-roberta——
    真实 NER 的候选覆盖更广，所以下面 R2/R3 的召回率是**保守估计**。
    """
    from app.recognizers import detect_lite_ner_spans, detect_rule_spans
    from app.schemas import EntityType, Strategy
    all_types = set(EntityType)
    rules, _ = detect_rule_spans(text, Strategy.MASK, [], all_types)
    lite, _ = detect_lite_ner_spans(text, Strategy.MASK, all_types)
    spans = rules + lite
    return [any(s.start < sent["end"] and s.end > sent["start"] for s in spans)
            for sent in sentences]


def compare_rules(docs: list[dict], cap: int) -> dict:
    """几种候选选句规则的召回率 / 上下文长度对照。"""
    rules = ["R0 现状(关键词 OR 中英混排, 前8句)", "R1 现状但上限提到16",
             "R2 句中含一二层候选*", "R3 R2 或关键词, 按候选数排序取前8*",
             "R5 ≤2000字全文, 超出才按R0路由", "R4 全文送入(上界)"]
    hit = Counter()
    tot = Counter()
    ctx = Counter()
    for doc in docs:
        text = doc["text"]
        sents = classify_sentences(text)
        bearing = candidate_bearing_sentences(text, sents)
        density = [sum(1 for _ in range(1)) if b else 0 for b in bearing]

        picks = {
            rules[0]: [s for s in sents if s["risky"]][:cap],
            rules[1]: [s for s in sents if s["risky"]][:cap * 2],
            rules[2]: [s for s, b in zip(sents, bearing) if b][:cap],
            rules[3]: sorted([s for s, b in zip(sents, bearing) if b or s["keyword"]],
                             key=lambda s: -(s["end"] - s["start"]))[:cap],
            rules[4]: sents if len(text) <= 2000 else [s for s in sents if s["risky"]][:cap],
            rules[5]: sents,
        }
        for name, chosen in picks.items():
            if not chosen:                        # 复刻兜底：一句都没选中就给前 1200 字
                chosen = [{"start": 0, "end": min(1200, len(text))}]
            ranges = [(s["start"], s["end"]) for s in chosen]
            ctx[name] += sum(t - s for s, t in ranges)
            for e in doc["entities"]:
                if e["label"] not in PII_LABELS:
                    continue
                tot[name] += 1
                if any(s <= e["start"] and e["end"] <= t for s, t in ranges):
                    hit[name] += 1
    _ = density
    return {name: {"recall": hit[name] / tot[name], "chars": ctx[name] / len(docs)}
            for name in rules}


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"生效参数: --doc-sizes {' '.join(map(str, args.doc_sizes))} "
          f"--analysis-size {args.analysis_size} --seed {args.seed}")
    samples = load_samples(ensure_cluener())
    print(f"CLUENER dev 样本数: {len(samples)}")
    print(f"实体总数: {sum(len(s['entities']) for s in samples)}")
    print(f"按标签: {dict(Counter(e['label'] for s in samples for e in s['entities']).most_common())}")
    print(f"PII 标签: {sorted(PII_LABELS)}")
    print(f"ignore 标签: {sorted(IGNORE_LABELS)}  （非 PII，不计入分母）")
    print(f"路由句数上限 llm_max_routed_sentences = {settings.llm_max_routed_sentences}\n")

    print(f"{'每篇句数':<10}{'文档数':<8}{'PII实体':<9}{'可见':<8}{'召回率':<9}"
          f"{'走兜底':<9}{'漏:无关键词':<13}{'漏:超8句截断':<12}")
    print("-" * 84)

    results, last = {}, None
    for size in args.doc_sizes:
        rng = random.Random(args.seed)
        docs = build_documents(samples, size, rng)
        res = evaluate(docs)
        st = res["stats"]
        total = st["visible"] + st["missed"]
        assert total > 0, f"size={size} 没有统计到任何 PII 实体"
        recall = st["visible"] / total
        results[size] = {"docs": len(docs), "total": total, "recall": round(recall, 4),
                         "mean_risky_sentence_ratio": round(res["mean_risky_ratio"], 4),
                         **{k: st[k] for k in sorted(st)}}
        print(f"{size:<10}{len(docs):<8}{total:<9}{st['visible']:<8}{recall:<9.1%}"
              f"{st['visible_fallback']:<9}{st['missed_no_keyword']:<13}{st['missed_truncated']:<12}")

    # 深度分析单独建一批文档。早先的版本复用了扫描列表的最后一档，
    # 导致改 --doc-sizes 会静默改掉下面几张表的口径，而表里不写自己用了多少句。
    rng = random.Random(args.seed)
    focus = build_documents(samples, args.analysis_size, rng)
    last = evaluate(focus)

    print(f"\n── 以下各表口径：每篇 {args.analysis_size} 句、{len(focus)} 篇文档 ──")
    print(f"【风险句占比】平均每篇只有 {last['mean_risky_ratio']:.1%} 的句子被判为风险句")
    print(f"【入选分支归因】{dict(last['branch'])}")
    print("\n【按实体类型的路由召回率】")
    for label, c in sorted(last["per_label"].items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {label:<14} {c['visible']:>4}/{c['total']:<5} = {c['visible']/c['total']:.1%}")

    comp = compare_rules(focus, settings.llm_max_routed_sentences)
    baseline_chars = comp["R0 现状(关键词 OR 中英混排, 前8句)"]["chars"]
    print(f"\n【选句规则对照】每篇 {args.analysis_size} 句，{len(focus)} 篇文档")
    print(f"{'规则':<36}{'路由召回率':<12}{'平均上下文字数':<16}{'相对现状':<10}")
    print("-" * 76)
    for name, v in comp.items():
        print(f"{name:<36}{v['recall']:<12.1%}{v['chars']:<16.0f}"
              f"{v['chars'] / baseline_chars:<10.2f}x")

    out_file = args.out / "routing_recall.json"
    results["_args"] = {"doc_sizes": args.doc_sizes, "analysis_size": args.analysis_size,
                        "seed": args.seed}
    results["_per_label"] = {k: dict(v) for k, v in last["per_label"].items()}
    results["_branch"] = dict(last["branch"])
    results["_rule_comparison"] = {k: {kk: round(vv, 4) for kk, vv in v.items()}
                                   for k, v in comp.items()}
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果写入 {out_file}")

    print("\n【读法】")
    print("  每篇 1 句 = 原始 CLUENER 样本，全部触发 1200 字兜底 → 召回率恒 100%，无意义")
    print("  '漏:无关键词'   = 该句既没命中 RISK_PATTERN 也不是中英混排")
    print("  '漏:超8句截断'  = 该句本身是风险句，但排在第 8 句之后被 risky[:8] 丢掉")
    print("  两条损失路径的改法不同：前者要改选句规则，后者要改上限或改成按风险排序")


if __name__ == "__main__":
    main(parse_args())
