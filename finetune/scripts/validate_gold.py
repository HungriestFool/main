"""校验 PrivShield gold JSONL 的结构、偏移和标注一致性。

用法:
    python finetune/scripts/validate_gold.py --file <jsonl>
    python finetune/scripts/validate_gold.py --file <targeted-smoke.jsonl> --allow-no-empty-examples
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm_adapter import RISK_PATTERN  # noqa: E402
from app.schemas import EntityType  # noqa: E402

CERTAINTIES = {"high", "medium", "low"}
DIFFICULTIES = {"easy", "implicit", "boundary", "decoy"}
LANGS = {"zh", "en", "zh-en"}
SCENARIOS = {"interview", "medical", "chat", "form", "news"}
ENTITY_LABELS = {entity_type.value for entity_type in EntityType}
REQUIRED_FIELDS = {
    "id",
    "text",
    "lang",
    "source",
    "scenario",
    "difficulty",
    "entities",
    "ignore_spans",
    "decoys",
    "user_requirement",
}
FORBIDDEN_FIELDS = {"context", "candidates"}
SENTENCE_PATTERN = re.compile(r".*?(?:[。！？!?\n]|$)", re.S)
HAN_PATTERN = re.compile(r"[\u4e00-\u9fff]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")
LATIN_SEQUENCE_PATTERN = re.compile(r"[A-Za-z]{2,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="待校验的 gold JSONL")
    parser.add_argument(
        "--allow-no-empty-examples",
        action="store_true",
        help="定向冒烟子集可没有空 entities/decoys；其余逐条 gold 断言仍全部执行",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    assert path.is_file(), f"gold 文件不存在: path={path}"
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        assert line.strip(), f"gold 含空行: path={path} line={line_number}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"JSON 解析失败: path={path} line={line_number} detail={exc}"
            ) from exc
        assert isinstance(record, dict), (
            f"gold 行必须是对象: path={path} line={line_number} type={type(record).__name__}"
        )
        records.append(record)
    assert records, f"gold 文件为空: path={path}"
    return records


def detect_lang(text: str) -> str | None:
    """两个以上拉丁词才把含中文文本视为中英混合。"""
    has_han = HAN_PATTERN.search(text) is not None
    has_latin = LATIN_PATTERN.search(text) is not None
    if not has_han:
        return "en" if has_latin else None
    latin_sequences = LATIN_SEQUENCE_PATTERN.findall(text)
    return "zh-en" if len(latin_sequences) >= 2 else "zh"


def detect_legacy_lang(text: str) -> str | None:
    """保留旧判据，只用于构建脚本打印口径迁移前后的分布。"""
    has_han = HAN_PATTERN.search(text) is not None
    has_latin = LATIN_PATTERN.search(text) is not None
    if has_han and has_latin:
        return "zh-en"
    if has_han:
        return "zh"
    if has_latin:
        return "en"
    return None


def sentence_for_span(text: str, start: int, end: int) -> str:
    """按规范的句末字符找到完整且唯一的实体所在句。"""
    matches = [
        match.group()
        for match in SENTENCE_PATTERN.finditer(text)
        if match.group() and match.start() <= start and end <= match.end()
    ]
    assert len(matches) == 1, (
        f"实体必须完整落在一句内: start={start} end={end} matches={len(matches)} "
        f"surface={text[start:end]!r}"
    )
    return matches[0]


def _validate_span(
    span: Any,
    *,
    text: str,
    record_id: str,
    collection: str,
    index: int,
) -> tuple[int, int, str]:
    location = f"id={record_id} {collection}[{index}]"
    assert isinstance(span, dict), f"span 必须是对象: {location} type={type(span).__name__}"
    for field in ("start", "end", "text"):
        assert field in span, f"span 缺字段: {location} field={field} actual={sorted(span)}"
    start, end, surface = span["start"], span["end"], span["text"]
    assert type(start) is int and type(end) is int, (
        f"span 偏移必须是整数: {location} start={start!r} end={end!r}"
    )
    assert 0 <= start < end <= len(text), (
        f"span 越界: {location} start={start} end={end} text_len={len(text)}"
    )
    assert isinstance(surface, str) and surface, (
        f"span text 必须是非空字符串: {location} value={surface!r}"
    )
    actual = text[start:end]
    assert actual == surface, (
        f"偏移不一致: {location} text[{start}:{end}]={actual!r} != {surface!r}"
    )
    return start, end, surface


def _validate_record(record: dict[str, Any], index: int) -> None:
    missing = REQUIRED_FIELDS - record.keys()
    assert not missing, f"gold 缺顶层字段: index={index} missing={sorted(missing)}"
    forbidden = FORBIDDEN_FIELDS & record.keys()
    assert not forbidden, f"gold 含派生字段: index={index} forbidden={sorted(forbidden)}"

    record_id = record["id"]
    text = record["text"]
    assert isinstance(record_id, str) and record_id, f"id 必须是非空字符串: index={index} id={record_id!r}"
    assert isinstance(text, str) and text, f"text 必须是完整非空原文: id={record_id} text={text!r}"
    assert isinstance(record["lang"], str) and record["lang"] in LANGS, (
        f"lang 非法: id={record_id} lang={record['lang']!r}"
    )
    expected_lang = detect_lang(text)
    assert expected_lang is not None, f"无法从文本判定 lang: id={record_id} text={text!r}"
    assert record["lang"] == expected_lang, (
        f"lang 与字符构成不符: id={record_id} actual={record['lang']!r} "
        f"expected={expected_lang!r}"
    )
    assert isinstance(record["source"], str) and record["source"], (
        f"source 必须是非空字符串: id={record_id} source={record['source']!r}"
    )
    assert isinstance(record["scenario"], str) and record["scenario"] in SCENARIOS, (
        f"scenario 非法: id={record_id} scenario={record['scenario']!r}"
    )
    assert isinstance(record["difficulty"], str) and record["difficulty"] in DIFFICULTIES, (
        f"difficulty 非法: id={record_id} difficulty={record['difficulty']!r}"
    )
    assert record["user_requirement"] is None or isinstance(record["user_requirement"], str), (
        f"user_requirement 非法: id={record_id} value={record['user_requirement']!r}"
    )

    all_ranges: list[tuple[int, int, str, int, str]] = []
    for collection in ("entities", "ignore_spans", "decoys"):
        spans = record[collection]
        assert isinstance(spans, list), (
            f"span 集合必须是列表: id={record_id} collection={collection} "
            f"type={type(spans).__name__}"
        )
        for span_index, span in enumerate(spans):
            start, end, surface = _validate_span(
                span,
                text=text,
                record_id=record_id,
                collection=collection,
                index=span_index,
            )
            all_ranges.append((start, end, collection, span_index, surface))

            if collection == "entities":
                for field in ("label", "certainty", "implicit", "keyword_context"):
                    assert field in span, (
                        f"entity 缺字段: id={record_id} index={span_index} "
                        f"field={field} actual={sorted(span)}"
                    )
                assert isinstance(span["label"], str) and span["label"] in ENTITY_LABELS, (
                    f"label 非 EntityType: id={record_id} index={span_index} "
                    f"label={span['label']!r} legal={sorted(ENTITY_LABELS)}"
                )
                assert isinstance(span["certainty"], str) and span["certainty"] in CERTAINTIES, (
                    f"certainty 非法: id={record_id} index={span_index} "
                    f"certainty={span['certainty']!r}"
                )
                assert type(span["implicit"]) is bool, (
                    f"implicit 必须是 bool: id={record_id} index={span_index} "
                    f"implicit={span['implicit']!r}"
                )
                assert type(span["keyword_context"]) is bool, (
                    f"keyword_context 必须是 bool: id={record_id} index={span_index} "
                    f"keyword_context={span['keyword_context']!r}"
                )
                sentence = sentence_for_span(text, start, end)
                risk_match = RISK_PATTERN.search(sentence)
                expected_keyword_context = risk_match is not None
                assert span["keyword_context"] == expected_keyword_context, (
                    f"keyword_context 派生错误: id={record_id} index={span_index} "
                    f"actual={span['keyword_context']} expected={expected_keyword_context} "
                    f"sentence={sentence!r}"
                )
                if record["source"] == "cluener2020-dev":
                    assert span["implicit"] is False, (
                        f"CLUENER 命名实体的 implicit 必须为 false: id={record_id} "
                        f"index={span_index} actual={span['implicit']}"
                    )
            elif collection == "ignore_spans":
                assert isinstance(span.get("reason"), str) and span["reason"], (
                    f"ignore_span 缺少非空 reason: id={record_id} index={span_index} "
                    f"reason={span.get('reason')!r}"
                )

    ordered = sorted(all_ranges, key=lambda item: (item[0], item[1], item[2], item[3]))
    for previous, current in zip(ordered, ordered[1:]):
        assert current[0] >= previous[1], (
            f"span 区间重叠: id={record_id} previous={previous} current={current}"
        )

    entity_ranges = {(span["start"], span["end"]) for span in record["entities"]}
    for decoy_index, decoy in enumerate(record["decoys"]):
        decoy_range = (decoy["start"], decoy["end"])
        assert decoy_range not in entity_ranges, (
            f"decoy 区间也出现在 entities: id={record_id} index={decoy_index} "
            f"range={decoy_range}"
        )

    if record["source"] == "cluener2020-dev":
        assert record["difficulty"] == "easy", (
            f"CLUENER difficulty 必须为 easy: id={record_id} "
            f"actual={record['difficulty']!r}"
        )


def collect_statistics(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    label_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    implicit_counts: Counter[str] = Counter()
    keyword_context_counts: Counter[str] = Counter()
    certainty_counts: Counter[str] = Counter()
    entity_count = ignore_count = decoy_count = 0

    for record in rows:
        lang_counts[record["lang"]] += 1
        difficulty_counts[record["difficulty"]] += 1
        entity_count += len(record["entities"])
        ignore_count += len(record["ignore_spans"])
        decoy_count += len(record["decoys"])
        for entity in record["entities"]:
            label_counts[entity["label"]] += 1
            certainty_counts[entity["certainty"]] += 1
            implicit_counts[str(entity["implicit"]).lower()] += 1
            keyword_context_counts[str(entity["keyword_context"]).lower()] += 1

    def ordered(counter: Counter[str]) -> dict[str, int]:
        return {key: counter[key] for key in sorted(counter)}

    return {
        "samples": len(rows),
        "entities": entity_count,
        "ignore_spans": ignore_count,
        "decoys": decoy_count,
        "all_spans": entity_count + ignore_count + decoy_count,
        "empty_entities": sum(not record["entities"] for record in rows),
        "empty_decoys": sum(not record["decoys"] for record in rows),
        "label": ordered(label_counts),
        "lang": ordered(lang_counts),
        "certainty": ordered(certainty_counts),
        "implicit": ordered(implicit_counts),
        "keyword_context": ordered(keyword_context_counts),
        "difficulty": ordered(difficulty_counts),
    }


def validate_records(
    records: Iterable[dict[str, Any]],
    *,
    origin: str = "<memory>",
    require_empty_examples: bool = True,
) -> dict[str, Any]:
    rows = list(records)
    assert rows, f"gold 数据为空: origin={origin}"
    seen_ids: set[str] = set()
    for index, record in enumerate(rows):
        assert isinstance(record, dict), (
            f"gold 记录必须是对象: origin={origin} index={index} type={type(record).__name__}"
        )
        _validate_record(record, index)
        record_id = record["id"]
        assert record_id not in seen_ids, f"gold id 重复: origin={origin} id={record_id!r}"
        seen_ids.add(record_id)

    stats = collect_statistics(rows)
    if require_empty_examples:
        assert stats["empty_entities"] > 0, (
            f"空 entities 样本占比不应为 0: origin={origin} "
            f"empty={stats['empty_entities']} samples={stats['samples']}"
        )
        assert stats["empty_decoys"] > 0, (
            f"空 decoys 样本占比不应为 0: origin={origin} "
            f"empty={stats['empty_decoys']} samples={stats['samples']}"
        )
    return stats


def print_statistics(stats: dict[str, Any], title: str) -> None:
    samples = stats["samples"]
    print(f"\n[{title}]")
    print(f"样本数: {samples}")
    print(f"entities 总数: {stats['entities']}")
    print(f"ignore_spans 总数: {stats['ignore_spans']}")
    print(f"decoys 总数: {stats['decoys']}")
    print(f"全部标注 span 总数: {stats['all_spans']}")
    print(
        f"空 entities 样本占比: {stats['empty_entities']}/{samples} "
        f"= {stats['empty_entities'] / samples:.2%}"
    )
    print(
        f"空 decoys 样本占比: {stats['empty_decoys']}/{samples} "
        f"= {stats['empty_decoys'] / samples:.2%}"
    )
    print(f"按 label: {stats['label']}")
    print(f"按 lang: {stats['lang']}")
    print(f"按 certainty: {stats['certainty']}")
    print(f"按 implicit: {stats['implicit']}")
    print(f"按 keyword_context: {stats['keyword_context']}")
    print(f"按 difficulty: {stats['difficulty']}")


def validate_file(
    path: Path,
    *,
    print_output: bool = True,
    require_empty_examples: bool = True,
) -> dict[str, Any]:
    resolved = path.resolve()
    records = read_jsonl(resolved)
    stats = validate_records(
        records,
        origin=str(resolved),
        require_empty_examples=require_empty_examples,
    )
    if print_output:
        print_statistics(stats, str(resolved))
        print("gold 校验通过")
    return stats


def main() -> None:
    args = parse_args()
    validate_file(
        args.file,
        require_empty_examples=not args.allow_no_empty_examples,
    )


if __name__ == "__main__":
    main()
