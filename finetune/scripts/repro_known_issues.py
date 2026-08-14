"""复现操作手册 1.7 节的三个已知问题，输出可引用的实测数字。

只依赖 pydantic + 后端纯 CPU 代码（正则、路由、merge_spans），
不加载 NER 模型、不调用 LLM，几秒钟跑完。

用法:
    cd <repo根目录>
    python finetune/scripts/repro_known_issues.py
    python finetune/scripts/repro_known_issues.py --only 1

设计说明:
    路径用 Path(__file__).resolve() 定位仓库根，不用相对路径——
    这个脚本会被从 IDE、终端、CI 反复运行，'./backend' 指向哪
    取决于当前工作目录，是最难察觉的一类 bug。
"""
import argparse
import re
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.anonymizer import redact_text  # noqa: E402
from app.llm_adapter import RISK_PATTERN, routed_context  # noqa: E402
from app.recognizers import (  # noqa: E402
    ADDRESS_PATTERN,
    EN_ORG_PATTERN,
    detect_lite_ner_spans,
    detect_rule_spans,
    merge_spans,
)
from app.schemas import EntityType, Span, Strategy  # noqa: E402

LINE = "=" * 78
MASK_ALL = set(EntityType)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", type=int, choices=[1, 2, 3], default=None,
                   help="只跑其中一个问题，默认三个都跑")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────
# 问题 ①：路由层把隐性隐私句过滤掉
# ─────────────────────────────────────────────────────────────────────────
PROBE_SENTENCES = [
    ("受访者的电话是13589078295。", True),
    ("姓名一栏他填的是化名。", False),
    ("微信号他不愿意透露。", False),
    ("他提到导师孙教授当年在协和实习过。", True),
    ("他弟弟去年从复旦毕业，现在在陆家嘴一家券商做量化。", True),
    ("他母亲退休前是市三中的语文老师。", True),
    ("采访在下午三点开始，天气不错。", False),
    ("整个过程持续了两个小时。", False),
    ("他说自己不太习惯被录音。", False),
    ("中途我们休息了十分钟。", False),
    ("最后他同意公开这段内容。", False),
]


def issue_1_routing():
    print(LINE)
    print("问题 ① 路由层过滤 —— llm_adapter.routed_context()")
    print(LINE)
    print(f"RISK_PATTERN = {RISK_PATTERN.pattern}\n")

    text = "".join(s for s, _ in PROBE_SENTENCES)
    routed = routed_context(text)

    print(f"{'#':<4}{'含隐私':<8}{'被路由':<8}文本")
    print("-" * 78)
    routed_hit = filtered = 0
    for i, (sent, has_privacy) in enumerate(PROBE_SENTENCES, 1):
        in_routed = sent.rstrip("。") in routed
        if has_privacy:
            routed_hit += in_routed
            filtered += not in_routed
        print(f"{i:<6}{'是' if has_privacy else '否':<9}{'✓' if in_routed else '✗':<9}{sent}")

    total = routed_hit + filtered
    print(f"\n含隐私句 {total} 句，进入模型 {routed_hit} 句，被过滤 {filtered} 句")
    print(f"→ 句子级路由召回率 {routed_hit}/{total} = {routed_hit / total:.0%}")
    assert filtered > 0, "隐性隐私句没有被过滤，路由规则可能已被队友修改，请重跑数据构造"

    print("\n【手册未记录的分支 A】routed_context 第 49 行还有一个 OR 条件：")
    print("  同时含中文和拉丁字母的句子无条件入选，与关键词无关。")
    for probe in ["他弟弟在券商做量化。", "他弟弟在券商做 quant。"]:
        kw = bool(RISK_PATTERN.search(probe))
        mixed = bool(re.search(r"[A-Za-z]", probe) and re.search(r"[\u4e00-\u9fff]", probe))
        print(f"    {probe:<26} 关键词={kw!s:<6} 中英混排={mixed!s:<6} → 路由={kw or mixed}")
    print("  影响：中英混合样本的路由召回率会虚高，不能和纯中文样本混在一起报。")

    print("\n【手册未记录的分支 B】selected = risky[:8] 取的是前 8 句，不是最高风险的 8 句。")
    long_text = "".join(f"第{i}位联系人的电话是1358907{i:04d}。" for i in range(1, 13))
    long_text += "他提到导师孙教授当年在协和实习过。"
    routed_long = routed_context(long_text)
    print(f"    13 句风险文本 → 选中 {len(routed_long.splitlines())} 句；"
          f"末句隐性隐私入选={'孙教授' in routed_long}")
    print("  影响：长文档里，靠后的隐私实体会被截断丢弃，与内容风险高低无关。")


# ─────────────────────────────────────────────────────────────────────────
# 问题 ②：边界错误的来源，以及 reject + add 这条修复路径
# ─────────────────────────────────────────────────────────────────────────
def issue_2_boundary():
    print("\n" + LINE)
    print("问题 ② 边界错误来源与 reject+add 修复路径")
    print(LINE)

    case = "他当年读研时住在海淀区知春路38号，手机13589078295。"
    print(f"原文: {case}\n")

    m = ADDRESS_PATTERN.search(case)
    print(f"ADDRESS_PATTERN 命中 {m.group()!r}  区间 [{m.start()}:{m.end()}]")
    print("→ 根因：[\\u4e00-\\u9fff]{2,5}(?:区|县) 没有左边界断言，")
    print("  '时住在海淀' + '区' 也能匹配，Python 取最左匹配，于是前缀被吃进去。")
    print("  这是 NER-LITE 正则产生的，不是 xlm-roberta 产生的。\n")

    lite, _ = detect_lite_ner_spans(case, Strategy.MASK, MASK_ALL)
    rules, _ = detect_rule_spans(case, Strategy.MASK, [], MASK_ALL)
    merged = merge_spans(case, rules + lite)
    print("merge_spans 之后的 span：")
    for s in merged:
        print(f"  {s.text!r:<26} {s.entity_type.value:<9} score={s.score:<6} "
              f"status={s.status:<9} conflict={s.conflict}")

    cands = [s for s in merged if s.status == "pending" or s.conflict]
    print(f"\n其中会作为 candidate 送进大模型的（status=pending 或 conflict）: {len(cands)} 条")
    for s in cands:
        print(f"  → {s.text!r}")
    print("  注意：这条 span 分数 0.91 本应直接 accepted，是因为和 LOCATION_PATTERN")
    print("  命中的 '海淀区' 重叠、被 merge_spans 标成 conflict 才漏进模型视野。")
    print("  换句话说，错误边界能不能被模型看见带有偶然性，不是设计保证。\n")

    def mk(t, et, score, status, sources):
        i = case.index(t)
        return Span(id=f"span_{uuid.uuid4().hex[:10]}", start=i, end=i + len(t), text=t,
                    entity_type=et, score=score, sources=sources, status=status,
                    strategy=Strategy.MASK)

    repaired = merge_spans(case, [
        mk("时住在海淀区知春路38号", EntityType.ADDRESS, 0.91, "rejected", ["NER-LITE"]),
        mk("海淀区知春路38号", EntityType.ADDRESS, 0.82, "accepted", ["LLM"]),
        mk("13589078295", EntityType.PHONE, 0.99, "accepted", ["RULE"]),
    ])
    print("模型执行 keep=false + addition 之后：")
    for s in repaired:
        print(f"  {s.text!r:<26} {s.entity_type.value:<9} status={s.status:<9} conflict={s.conflict}")

    print()
    for label, include_pending in (("strict（后端默认）", True), ("standard", False)):
        out = redact_text(case, repaired, Strategy.MASK, 2, include_pending=include_pending)
        print(f"  risk_level={label:<18} → {out}")
    print("\n→ reject+add 有效，但修正后的 span 因为赢了 overlap 会被降级成 pending。")
    print("  strict 模式（ProcessingConfig 默认）下照常打码；standard 模式下不打码。")
    print("  评测必须固定 risk_level，否则同一份模型输出会得到两种端到端结果。")


# ─────────────────────────────────────────────────────────────────────────
# 问题 ③：英文机构正则漏检
# ─────────────────────────────────────────────────────────────────────────
EN_ORG_PROBES = [
    "He works at Tencent AI Lab in Shenzhen.",
    "She joined ByteDance Research last year.",
    "He is a PhD student at Tsinghua University.",
    "They founded DeepSeek AI in Hangzhou.",
    "Contact the Peking Union Medical College office.",
    "He moved to Alibaba Group after graduation.",
    "The paper came out of Microsoft Research Asia.",
    "She interned at Goldman Sachs.",
]


def issue_3_en_org():
    print("\n" + LINE)
    print("问题 ③ EN_ORG_PATTERN 覆盖范围")
    print(LINE)
    print("后缀白名单: University|College|Hospital|Institute|Company|Corporation|Corp|Ltd\n")

    hit = 0
    for probe in EN_ORG_PROBES:
        found = [m.group(1) for m in EN_ORG_PATTERN.finditer(probe)]
        hit += bool(found)
        print(f"  {'✓' if found else '✗'}  {probe:<50} {found}")
    n = len(EN_ORG_PROBES)
    print(f"\n→ {n} 条含英文机构的探针，命中 {hit}，漏检 {n - hit}（{(n - hit) / n:.0%}）")
    print("  这批漏检是大模型层该赚的分，注意在评测里单独切出来报。")


def main(args):
    runners = {1: issue_1_routing, 2: issue_2_boundary, 3: issue_3_en_org}
    for key in ([args.only] if args.only else [1, 2, 3]):
        runners[key]()
    print("\n" + LINE)
    print("说明：以上均为纯规则层行为，与 Qwen3-14B 是否微调无关。")
    print("阶段 1 会把问题 ① 的句子级数字换成实体级路由召回率。")
    print(LINE)


if __name__ == "__main__":
    main(parse_args())
