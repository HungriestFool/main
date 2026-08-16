"""从 CLUENER2020 dev 构建冻结的 Test-A 和开发集。

默认输出:
    finetune/data/processed/testset_a_cluener_800.jsonl
    finetune/data/processed/devset_cluener_543.jsonl
    finetune/manifests/<数据文件名>.manifest.json

用法:
    python finetune/scripts/build_test_set.py
    python finetune/scripts/build_test_set.py --limit 40 --test-size 24 --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm_adapter import RISK_PATTERN  # noqa: E402

try:  # 既支持直接运行脚本，也支持作为 finetune.scripts 模块导入。
    from .validate_gold import (
        detect_lang,
        detect_legacy_lang,
        print_statistics,
        sentence_for_span,
        validate_file,
        validate_records,
    )
except ImportError:  # pragma: no cover - 直接运行时没有 package 上下文
    from validate_gold import (
        detect_lang,
        detect_legacy_lang,
        print_statistics,
        sentence_for_span,
        validate_file,
        validate_records,
    )

DEFAULT_INPUT = REPO_ROOT / "finetune" / "data" / "raw" / "cluener_public" / "dev.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "finetune" / "data" / "processed"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "finetune" / "manifests"
EXPECTED_SOURCE_SAMPLES = 1343
EXPECTED_RAW_SPANS = 3072
EXPECTED_IGNORE_SPANS = 1033
EXPECTED_SEED = 42
EXPECTED_TEST_SAMPLES = 800
SOURCE = "cluener2020-dev"
SCENARIO = "news"
ADDRESS_MARKERS = ("路", "街", "巷", "号", "小区", "大厦")
DIRECT_ENTITY_MAP = {
    "name": ("PERSON", "high"),
    "company": ("ORG", "high"),
    "organization": ("ORG", "high"),
    "government": ("ORG", "high"),
    "scene": ("LOCATION", "medium"),
}
IGNORE_LABELS = {"position", "game", "book", "movie"}
KNOWN_RAW_LABELS = set(DIRECT_ENTITY_MAP) | IGNORE_LABELS | {"address"}
EXPECTED_SPLIT_DISTRIBUTIONS = {
    "Test-A": {
        "entities": 1232,
        "ignore_spans": 616,
        "label": {"ADDRESS": 25, "LOCATION": 337, "ORG": 597, "PERSON": 273},
        "certainty": {"high": 895, "medium": 337},
    },
    "dev": {
        "entities": 807,
        "ignore_spans": 417,
        "label": {"ADDRESS": 26, "LOCATION": 194, "ORG": 395, "PERSON": 192},
        "certainty": {"high": 613, "medium": 194},
    },
    "Test-A + dev": {
        "entities": 2039,
        "ignore_spans": 1033,
        "label": {"ADDRESS": 51, "LOCATION": 531, "ORG": 992, "PERSON": 465},
        "certainty": {"high": 1508, "medium": 531},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CLUENER dev.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=int, default=800)
    parser.add_argument(
        "--limit",
        type=int,
        help="只取原始文件前 N 条，用于小样本验证；正式构建时不要传",
    )
    parser.add_argument("--dry-run", action="store_true", help="只转换、校验和打印，不写文件")
    return parser.parse_args()


def _load_raw_rows(path: Path) -> list[dict[str, Any]]:
    assert path.is_file(), f"CLUENER dev 文件不存在: path={path}"
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        assert line.strip(), f"CLUENER dev 含空行: path={path} line={line_number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"CLUENER JSON 解析失败: path={path} line={line_number} detail={exc}"
            ) from exc
        assert isinstance(row, dict), (
            f"CLUENER 行必须是对象: path={path} line={line_number} type={type(row).__name__}"
        )
        assert isinstance(row.get("text"), str) and row["text"], (
            f"CLUENER text 非法: path={path} line={line_number} text={row.get('text')!r}"
        )
        assert isinstance(row.get("label"), dict), (
            f"CLUENER label 非法: path={path} line={line_number} label={row.get('label')!r}"
        )
        rows.append(row)
    assert rows, f"CLUENER dev 为空: path={path}"
    return rows


def _entity_mapping(raw_label: str, surface: str) -> tuple[str, str]:
    if raw_label == "address":
        # 这里严格复用标注规范的字符特征；语义修正会改变冻结集口径。
        label = "ADDRESS" if any(m in surface for m in ADDRESS_MARKERS) else "LOCATION"
        certainty = "high" if label == "ADDRESS" else "medium"
        return label, certainty
    assert raw_label in DIRECT_ENTITY_MAP, (
        f"CLUENER 实体标签没有映射: raw_label={raw_label!r} surface={surface!r}"
    )
    return DIRECT_ENTITY_MAP[raw_label]


def _convert_row(row: dict[str, Any], source_index: int) -> tuple[dict[str, Any], Counter[str]]:
    text = row["text"]
    entities: list[dict[str, Any]] = []
    ignore_spans: list[dict[str, Any]] = []
    raw_counts: Counter[str] = Counter()

    unknown_labels = set(row["label"]) - KNOWN_RAW_LABELS
    assert not unknown_labels, (
        f"CLUENER 出现未知标签: source_index={source_index} labels={sorted(unknown_labels)}"
    )
    for raw_label, surfaces in row["label"].items():
        assert isinstance(surfaces, dict), (
            f"CLUENER surface 映射非法: source_index={source_index} "
            f"raw_label={raw_label!r} type={type(surfaces).__name__}"
        )
        for surface, spans in surfaces.items():
            assert isinstance(surface, str) and surface, (
                f"CLUENER surface 非法: source_index={source_index} "
                f"raw_label={raw_label!r} surface={surface!r}"
            )
            assert isinstance(spans, list) and spans, (
                f"CLUENER spans 非法: source_index={source_index} "
                f"raw_label={raw_label!r} surface={surface!r} spans={spans!r}"
            )
            # 同一 surface 可能在一句里出现多次，必须保留每一个 span。
            for start, end_inclusive in spans:
                end = end_inclusive + 1
                assert text[start:end] == surface, \
                    f"偏移转换失败: text[{start}:{end}]={text[start:end]!r} != {surface!r}"
                raw_counts[raw_label] += 1

                if raw_label in IGNORE_LABELS:
                    ignore_spans.append(
                        {
                            "start": start,
                            "end": end,
                            "text": surface,
                            "reason": f"CLUENER {raw_label} 不属于 EntityType 十类",
                        }
                    )
                    continue

                label, certainty = _entity_mapping(raw_label, surface)
                sentence = sentence_for_span(text, start, end)
                keyword_context = RISK_PATTERN.search(sentence) is not None
                entities.append(
                    {
                        "start": start,
                        "end": end,
                        "text": surface,
                        "label": label,
                        "certainty": certainty,
                        # CLUENER 是公开 NER 数据，所有实体按定义都是命名实体。
                        "implicit": False,
                        "keyword_context": keyword_context,
                    }
                )

    entities.sort(key=lambda span: (span["start"], span["end"], span["label"], span["text"]))
    ignore_spans.sort(key=lambda span: (span["start"], span["end"], span["text"]))
    lang = detect_lang(text)
    assert lang is not None, (
        f"无法从文本判定 lang: source_index={source_index} text={text!r}"
    )
    record = {
        "id": f"cluener_dev_{source_index:05d}",
        "text": text,
        "lang": lang,
        "source": SOURCE,
        "scenario": SCENARIO,
        "difficulty": "easy",
        "entities": entities,
        "ignore_spans": ignore_spans,
        "decoys": [],
        "user_requirement": None,
    }
    assert all(entity["implicit"] is False for entity in record["entities"]), (
        f"CLUENER implicit 派生错误: id={record['id']} "
        f"implicit={[entity['implicit'] for entity in record['entities']]}"
    )
    return record, raw_counts


def load_and_convert(path: Path, limit: int | None = None) -> tuple[list[dict[str, Any]], Counter[str]]:
    raw_rows = _load_raw_rows(path.resolve())
    if limit is not None:
        assert 1 < limit <= len(raw_rows), (
            f"limit 必须在 [2, {len(raw_rows)}] 内: limit={limit}"
        )
        raw_rows = raw_rows[:limit]

    records: list[dict[str, Any]] = []
    raw_counts: Counter[str] = Counter()
    for source_index, row in enumerate(raw_rows):
        record, row_counts = _convert_row(row, source_index)
        records.append(record)
        raw_counts.update(row_counts)
    assert sum(raw_counts.values()) == sum(
        len(record["entities"]) + len(record["ignore_spans"]) for record in records
    ), (
        f"原始 span 在映射时丢失: raw={sum(raw_counts.values())} "
        f"mapped={sum(len(record['entities']) + len(record['ignore_spans']) for record in records)}"
    )
    return records, raw_counts


def split_records(
    records: list[dict[str, Any]], seed: int, test_size: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assert 0 < test_size < len(records), (
        f"test_size 必须小于样本总数: test_size={test_size} total={len(records)}"
    )
    shuffled = records[:]
    random.Random(seed).shuffle(shuffled)
    test_records = shuffled[:test_size]
    dev_records = shuffled[test_size:]

    test_ids = {record["id"] for record in test_records}
    dev_ids = {record["id"] for record in dev_records}
    overlap = test_ids & dev_ids
    assert not overlap, f"Test-A 与 dev id 重叠: count={len(overlap)} ids={sorted(overlap)}"
    assert len(test_records) + len(dev_records) == len(records), (
        f"切分样本数不守恒: test={len(test_records)} dev={len(dev_records)} "
        f"total={len(records)}"
    )
    assert test_ids | dev_ids == {record["id"] for record in records}, (
        f"切分后 id 不守恒: split={len(test_ids | dev_ids)} total={len(records)}"
    )
    test_texts = {record["text"] for record in test_records}
    dev_texts = {record["text"] for record in dev_records}
    duplicate_texts = test_texts & dev_texts
    assert not duplicate_texts, (
        f"Test-A 与 dev 原文重复: count={len(duplicate_texts)} "
        f"examples={sorted(duplicate_texts)[:3]}"
    )
    return test_records, dev_records


def _ordered_counts(values: list[str]) -> dict[str, int]:
    counts = Counter(values)
    return {key: counts[key] for key in sorted(counts)}


def _lang_comparison(records: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    old_distribution = _ordered_counts(
        [detected for record in records if (detected := detect_legacy_lang(record["text"]))]
    )
    new_distribution = _ordered_counts([record["lang"] for record in records])
    recalculated = _ordered_counts(
        [detected for record in records if (detected := detect_lang(record["text"]))]
    )
    assert new_distribution == recalculated, (
        f"新 lang 派生与落盘值不一致: actual={new_distribution} expected={recalculated}"
    )
    assert new_distribution.get("zh-en", 0) <= old_distribution.get("zh-en", 0), (
        f"新 lang 规则不应增加 zh-en: old={old_distribution} new={new_distribution}"
    )
    return old_distribution, new_distribution


def _assert_frozen_distribution(stats: dict[str, Any], title: str) -> None:
    expected = EXPECTED_SPLIT_DISTRIBUTIONS[title]
    for field in ("entities", "ignore_spans", "label", "certainty"):
        assert stats[field] == expected[field], (
            f"派生字段改动影响了冻结分布: split={title} field={field} "
            f"actual={stats[field]} expected={expected[field]}"
        )
    assert stats["implicit"] == {"false": stats["entities"]}, (
        f"CLUENER implicit 必须全部为 false: split={title} actual={stats['implicit']}"
    )
    assert stats["difficulty"] == {"easy": stats["samples"]}, (
        f"CLUENER difficulty 必须全部为 easy: split={title} actual={stats['difficulty']}"
    )
    keyword_total = sum(stats["keyword_context"].values())
    assert keyword_total == stats["entities"], (
        f"keyword_context 计数不守恒: split={title} total={keyword_total} "
        f"entities={stats['entities']}"
    )


def _jsonl_payload(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _generator_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"读取 generator_commit 失败: returncode={result.returncode} stderr={result.stderr!r}"
    )
    commit = result.stdout.strip()
    assert commit, f"generator_commit 为空: stdout={result.stdout!r}"
    return commit


def write_dataset(
    records: list[dict[str, Any]],
    *,
    data_path: Path,
    manifest_dir: Path,
    created_at: str,
    generator_commit: str,
    derive_args: str,
    source_file: str,
    source_sha256: str,
) -> tuple[Path, str]:
    # 显式写 UTF-8/LF，避免 Windows 与 Linux 为同一数据算出不同 sha256。
    payload = _jsonl_payload(records).encode("utf-8")
    line_count = payload.count(b"\n")
    assert line_count == len(records), (
        f"数据文件行数不符: path={data_path} lines={line_count} expected={len(records)}"
    )
    digest = hashlib.sha256(payload).hexdigest()
    source_distribution = dict(sorted(Counter(record["source"] for record in records).items()))
    manifest = {
        "file": data_path.name,
        "sha256": digest,
        "n_samples": len(records),
        "created_at": created_at,
        "generator_commit": generator_commit,
        "derive_args": derive_args,
        "source_distribution": source_distribution,
        "source_file": source_file,
        "source_sha256": source_sha256,
    }
    manifest_path = manifest_dir / f"{data_path.name}.manifest.json"

    # 先完成两边的一致性预检，避免失败后留下半套冻结产物。
    if data_path.exists():
        existing = data_path.read_bytes()
        assert existing == payload, (
            f"冻结数据已存在且内容不同，拒绝覆盖: path={data_path} "
            f"existing_sha256={_sha256(data_path)}"
        )
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stable_keys = {
            "file",
            "sha256",
            "n_samples",
            "derive_args",
            "source_distribution",
            "source_file",
            "source_sha256",
        }
        differences = {
            key: (existing_manifest.get(key), manifest[key])
            for key in stable_keys
            if existing_manifest.get(key) != manifest[key]
        }
        assert not differences, (
            f"冻结 manifest 已存在且内容不同，拒绝覆盖: path={manifest_path} "
            f"differences={differences}"
        )

    data_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        data_path.write_bytes(payload)
    if not manifest_path.exists():
        manifest_path.write_bytes(
            (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        )
    assert manifest["sha256"] == _sha256(data_path), (
        f"manifest sha256 与数据文件不一致: path={data_path} "
        f"manifest={manifest['sha256']} actual={_sha256(data_path)}"
    )
    return manifest_path, digest


def main() -> None:
    args = parse_args()
    if args.limit is not None:
        assert args.dry_run, f"--limit 只允许配合 --dry-run: limit={args.limit}"
    else:
        assert args.input.resolve() == DEFAULT_INPUT.resolve(), (
            f"正式 Test-A 数据源不可变: actual={args.input.resolve()} "
            f"expected={DEFAULT_INPUT.resolve()}"
        )
        assert args.seed == EXPECTED_SEED, (
            f"正式 Test-A 必须使用固定 seed: actual={args.seed} expected={EXPECTED_SEED}"
        )
        assert args.test_size == EXPECTED_TEST_SAMPLES, (
            f"正式 Test-A 规模不可变: actual={args.test_size} expected={EXPECTED_TEST_SAMPLES}"
        )

    records, raw_counts = load_and_convert(args.input, args.limit)
    if args.limit is None:
        assert len(records) == EXPECTED_SOURCE_SAMPLES, (
            f"CLUENER dev 样本数变化: actual={len(records)} expected={EXPECTED_SOURCE_SAMPLES}"
        )
        assert sum(raw_counts.values()) == EXPECTED_RAW_SPANS, (
            f"CLUENER 实体总数变化: actual={sum(raw_counts.values())} "
            f"expected={EXPECTED_RAW_SPANS}"
        )
        actual_ignore = sum(len(record["ignore_spans"]) for record in records)
        assert actual_ignore == EXPECTED_IGNORE_SPANS, (
            f"ignore_spans 总数变化: actual={actual_ignore} expected={EXPECTED_IGNORE_SPANS}"
        )

    test_records, dev_records = split_records(records, args.seed, args.test_size)
    require_empty = args.limit is None
    test_stats = validate_records(
        test_records,
        origin="Test-A memory",
        require_empty_examples=require_empty,
    )
    dev_stats = validate_records(
        dev_records,
        origin="dev memory",
        require_empty_examples=require_empty,
    )
    combined_stats = validate_records(
        [*test_records, *dev_records],
        origin="Test-A + dev memory",
        require_empty_examples=require_empty,
    )
    assert combined_stats["all_spans"] == sum(raw_counts.values()), (
        f"映射前后 span 总数不一致: mapped={combined_stats['all_spans']} "
        f"raw={sum(raw_counts.values())}"
    )
    if args.limit is None:
        assert len(test_records) == 800 and len(dev_records) == 543, (
            f"冻结切分规模不符: test={len(test_records)} dev={len(dev_records)}"
        )
        assert combined_stats["all_spans"] == EXPECTED_RAW_SPANS, (
            f"冻结集标注总数不符: actual={combined_stats['all_spans']} "
            f"expected={EXPECTED_RAW_SPANS}"
        )
        assert combined_stats["ignore_spans"] == EXPECTED_IGNORE_SPANS, (
            f"冻结集 ignore_spans 总数不符: actual={combined_stats['ignore_spans']} "
            f"expected={EXPECTED_IGNORE_SPANS}"
        )
        for title, stats in (
            ("Test-A", test_stats),
            ("dev", dev_stats),
            ("Test-A + dev", combined_stats),
        ):
            _assert_frozen_distribution(stats, title)

    test_old_lang, test_new_lang = _lang_comparison(test_records)
    dev_old_lang, dev_new_lang = _lang_comparison(dev_records)
    combined_old_lang, combined_new_lang = _lang_comparison([*test_records, *dev_records])
    if args.limit is None:
        assert combined_new_lang.get("zh-en", 0) < combined_old_lang.get("zh-en", 0), (
            f"新 lang 规则应显著减少 zh-en: old={combined_old_lang} new={combined_new_lang}"
        )

    print(f"原始 CLUENER: 样本={len(records)} span={sum(raw_counts.values())} 按类别={dict(sorted(raw_counts.items()))}")
    print(
        f"切分断言: Test-A={len(test_records)} dev={len(dev_records)} "
        f"合计={len(records)} id_overlap=0"
    )
    print_statistics(test_stats, "Test-A")
    print_statistics(dev_stats, "dev")
    print_statistics(combined_stats, "Test-A + dev")
    print("\n[lang 新旧规则对比]")
    print(f"Test-A 旧规则: {test_old_lang}")
    print(f"Test-A 新规则: {test_new_lang}")
    print(f"dev 旧规则: {dev_old_lang}")
    print(f"dev 新规则: {dev_new_lang}")
    print(f"Test-A + dev 旧规则: {combined_old_lang}")
    print(f"Test-A + dev 新规则: {combined_new_lang}")

    if args.dry_run:
        print("\ndry-run: 未写数据文件或 manifest")
        return

    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    generator_commit = _generator_commit()
    derive_args = f"--seed {args.seed} --test-size {args.test_size}"
    source_file = DEFAULT_INPUT.relative_to(REPO_ROOT).as_posix()
    source_sha256 = _sha256(args.input.resolve())
    test_path = args.output_dir.resolve() / f"testset_a_cluener_{len(test_records)}.jsonl"
    dev_path = args.output_dir.resolve() / f"devset_cluener_{len(dev_records)}.jsonl"
    test_manifest, test_sha = write_dataset(
        test_records,
        data_path=test_path,
        manifest_dir=args.manifest_dir.resolve(),
        created_at=created_at,
        generator_commit=generator_commit,
        derive_args=derive_args,
        source_file=source_file,
        source_sha256=source_sha256,
    )
    dev_manifest, dev_sha = write_dataset(
        dev_records,
        data_path=dev_path,
        manifest_dir=args.manifest_dir.resolve(),
        created_at=created_at,
        generator_commit=generator_commit,
        derive_args=derive_args,
        source_file=source_file,
        source_sha256=source_sha256,
    )

    # 重新从落盘 JSONL 读取，避免只验证内存对象而漏掉序列化问题。
    assert validate_file(test_path, print_output=False) == test_stats, (
        f"Test-A 落盘前后统计不一致: path={test_path}"
    )
    assert validate_file(dev_path, print_output=False) == dev_stats, (
        f"dev 落盘前后统计不一致: path={dev_path}"
    )
    print(f"\n数据文件: {test_path} / {len(test_records)} / {test_sha}")
    print(f"manifest: {test_manifest}")
    print(f"数据文件: {dev_path} / {len(dev_records)} / {dev_sha}")
    print(f"manifest: {dev_manifest}")


if __name__ == "__main__":
    main()
