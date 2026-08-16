"""Detect silent candidate/routing changes after backend pipeline updates.

The baseline is intentionally small and deterministic.  It fingerprints the
observable rule + NER-LITE merge result and routed intervals without including
random span ids or timing fields.

Usage:
    python finetune/scripts/check_pipeline_compat.py
    python finetune/scripts/check_pipeline_compat.py --baseline <path>
"""

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm_adapter import routed_context  # noqa: E402
from app.recognizers import (  # noqa: E402
    detect_lite_ner_spans,
    detect_rule_spans,
    merge_spans,
)
from app.schemas import EntityType, Strategy  # noqa: E402

DEFAULT_BASELINE = REPO_ROOT / "finetune" / "manifests" / "pipeline_baseline.json"
BASELINE_SCHEMA_VERSION = 1
ROUTED_LINE_PATTERN = re.compile(r"\[(\d+):(\d+)\] (.*)", re.S)

CUSTOM_RULES = [
    {
        "id": "pipeline-probe-custom",
        "name": "固定探针自定义词",
        "kind": "keyword",
        "pattern": "ORION-7",
        "entity_type": "CUSTOM",
        "enabled": True,
        "case_sensitive": True,
    }
]

# 这些文本既覆盖十类实体，也固定容易被边界、重叠和路由上限影响的行为。
PROBES = [
    {"id": "cn_person_location", "text": "我叫王洋，在北京工作。"},
    {
        "id": "cn_person_org",
        "text": "采访对象姓名：彭小军，现就读于中国人民大学。",
    },
    {"id": "address_overlap", "text": "请寄到北京市海淀区知春路38号。"},
    {"id": "mobile_phone", "text": "联系电话：+86 13800138000。"},
    {"id": "landline_phone", "text": "备用电话：020-1234-5678。"},
    {"id": "email", "text": "邮箱：alice.smith+lab@example.co.uk。"},
    {"id": "id_card", "text": "身份证号：11010519491231002X。"},
    {"id": "bank_card_overlap", "text": "银行卡号：4111 1111 1111 1111。"},
    {"id": "passport", "text": "护照号：E12345678。"},
    {
        "id": "english_person_org_location",
        "text": "Dr. Alice Morgan works at Northbridge Institute in London.",
    },
    {"id": "custom_keyword", "text": "项目代号是ORION-7，请勿公开。"},
    {"id": "mixed_latin", "text": "版本 Alpha Beta 已发布。"},
    {"id": "routing_fallback", "text": "今天晴朗，适合散步。"},
    {
        "id": "routing_cap",
        "text": "电话一。电话二。电话三。电话四。电话五。电话六。电话七。电话八。电话九。",
    },
    {
        "id": "boundary_negatives",
        "text": "边界负例：9138001380007、ZE12345678Q、x@example。",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    return parser.parse_args()


def _normalize_score(score: float | None) -> float | None:
    return None if score is None else round(score, 6)


def _parse_routed_ranges(text: str) -> list[list[int]]:
    ranges: list[list[int]] = []
    routed = routed_context(text)
    for line in routed.splitlines():
        match = ROUTED_LINE_PATTERN.fullmatch(line)
        assert match, f"routed_context 输出格式变了: line={line!r}"
        start, end = int(match.group(1)), int(match.group(2))
        selected_text = match.group(3)
        assert 0 <= start < end <= len(text), (
            f"routed_context 区间越界: start={start} end={end} len={len(text)}"
        )
        assert text[start:end] == selected_text, (
            "routed_context 区间与文本不一致: "
            f"text[{start}:{end}]={text[start:end]!r} selected={selected_text!r}"
        )
        ranges.append([start, end])
    assert ranges, f"routed_context 未返回区间: text={text!r} routed={routed!r}"
    return ranges


def _run_probe(probe: dict[str, str]) -> tuple[dict[str, Any], str, str]:
    text = probe["text"]
    enabled_types = set(EntityType)
    rule_spans, rule_trace = detect_rule_spans(
        text,
        Strategy.MASK,
        custom_rules=CUSTOM_RULES,
        enabled_types=enabled_types,
    )
    lite_spans, lite_trace = detect_lite_ner_spans(
        text,
        Strategy.MASK,
        enabled_types=enabled_types,
        language="auto",
    )
    assert rule_trace.status == "done", (
        f"规则探针未完成: id={probe['id']} status={rule_trace.status} "
        f"detail={rule_trace.detail}"
    )
    assert lite_trace.status == "done", (
        f"NER-LITE 探针未完成: id={probe['id']} status={lite_trace.status} "
        f"detail={lite_trace.detail}"
    )
    assert rule_trace.count == len(rule_spans), (
        f"规则 trace 计数不一致: id={probe['id']} trace={rule_trace.count} "
        f"actual={len(rule_spans)}"
    )
    assert lite_trace.count == len(lite_spans), (
        f"NER-LITE trace 计数不一致: id={probe['id']} trace={lite_trace.count} "
        f"actual={len(lite_spans)}"
    )

    merged = merge_spans(text, rule_spans + lite_spans)
    for span in merged:
        assert text[span.start : span.end] == span.text, (
            f"合并后 span 偏移错误: id={probe['id']} start={span.start} "
            f"end={span.end} actual={text[span.start:span.end]!r} span={span.text!r}"
        )
    candidates = sorted(
        [
            [
                span.text,
                span.entity_type.value,
                _normalize_score(span.score),
                span.status,
                span.conflict,
            ]
            for span in merged
        ],
        key=lambda item: (
            item[0],
            item[1],
            -1.0 if item[2] is None else item[2],
            item[3],
            item[4],
        ),
    )
    result = {
        "id": probe["id"],
        "text": text,
        "candidates": candidates,
        "routed_ranges": _parse_routed_ranges(text),
    }
    return result, rule_trace.detail, lite_trace.detail


def build_snapshot() -> tuple[dict[str, Any], list[str], list[str]]:
    probe_results = []
    rule_details = []
    lite_details = []
    seen_ids: set[str] = set()
    for probe in PROBES:
        probe_id = probe["id"]
        assert probe_id not in seen_ids, f"探针 id 重复: id={probe_id!r}"
        seen_ids.add(probe_id)
        result, rule_detail, lite_detail = _run_probe(probe)
        probe_results.append(result)
        rule_details.append(rule_detail)
        lite_details.append(lite_detail)
    probe_results.sort(key=lambda item: item["id"])
    return (
        {"schema_version": BASELINE_SCHEMA_VERSION, "probes": probe_results},
        rule_details,
        lite_details,
    )


def _canonical_bytes(snapshot: dict[str, Any]) -> bytes:
    return json.dumps(
        snapshot,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _snapshot_sha256(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(snapshot)).hexdigest()


def _ordered_counts(values: list[str]) -> dict[str, int]:
    counts = Counter(values)
    return {key: counts[key] for key in sorted(counts)}


def _print_statistics(
    snapshot: dict[str, Any], sha256: str, rule_details: list[str], lite_details: list[str]
) -> None:
    probes = snapshot["probes"]
    candidates = [candidate for probe in probes for candidate in probe["candidates"]]
    entity_types = _ordered_counts([candidate[1] for candidate in candidates])
    statuses = _ordered_counts([candidate[3] for candidate in candidates])
    conflicts = _ordered_counts(
        ["true" if candidate[4] else "false" for candidate in candidates]
    )
    empty = sum(not probe["candidates"] for probe in probes)
    routed_count = sum(len(probe["routed_ranges"]) for probe in probes)
    print(f"探针数: {len(probes)}")
    print(f"候选总数: {len(candidates)}")
    print(f"空候选探针: {empty}/{len(probes)}")
    print(f"按 entity_type: {entity_types}")
    print(f"按 status: {statuses}")
    print(f"按 conflict: {conflicts}")
    print(f"路由区间总数: {routed_count}")
    print("rule trace.status: done")
    print(f"rule trace.detail: {sorted(set(rule_details))}")
    print("NER-LITE trace.status: done")
    print(f"NER-LITE trace.detail: {sorted(set(lite_details))}")
    print(f"pipeline sha256: {sha256}")


def _assert_all_entity_types(snapshot: dict[str, Any]) -> None:
    observed = {
        candidate[1]
        for probe in snapshot["probes"]
        for candidate in probe["candidates"]
    }
    expected = {entity_type.value for entity_type in EntityType}
    assert observed == expected, (
        f"探针未覆盖全部实体类型: observed={sorted(observed)} expected={sorted(expected)}"
    )


def _write_baseline(path: Path, snapshot: dict[str, Any], sha256: str) -> None:
    baseline = {
        "schema_version": snapshot["schema_version"],
        "sha256": sha256,
        "probes": snapshot["probes"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(baseline, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.write_bytes(payload)


def _load_baseline(path: Path) -> tuple[dict[str, Any], str]:
    baseline = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(baseline, dict), f"基线顶层必须是对象: actual={type(baseline).__name__}"
    assert baseline.get("schema_version") == BASELINE_SCHEMA_VERSION, (
        "基线 schema_version 不兼容: "
        f"actual={baseline.get('schema_version')!r} expected={BASELINE_SCHEMA_VERSION}"
    )
    probes = baseline.get("probes")
    assert isinstance(probes, list), f"基线 probes 必须是列表: actual={type(probes).__name__}"
    probe_ids = [probe.get("id") for probe in probes if isinstance(probe, dict)]
    assert len(probe_ids) == len(probes), (
        f"基线 probe 项必须是对象: valid={len(probe_ids)} total={len(probes)}"
    )
    assert len(probe_ids) == len(set(probe_ids)), f"基线 probe id 重复: ids={probe_ids}"
    snapshot = {"schema_version": baseline["schema_version"], "probes": probes}
    stored_sha256 = baseline.get("sha256")
    actual_sha256 = _snapshot_sha256(snapshot)
    assert stored_sha256 == actual_sha256, (
        f"基线自身 sha256 错误: stored={stored_sha256!r} actual={actual_sha256}"
    )
    return snapshot, stored_sha256


def _print_probe_diffs(
    baseline_snapshot: dict[str, Any], current_snapshot: dict[str, Any]
) -> None:
    baseline_probes = {probe["id"]: probe for probe in baseline_snapshot["probes"]}
    current_probes = {probe["id"]: probe for probe in current_snapshot["probes"]}
    ordered_ids = [probe["id"] for probe in baseline_snapshot["probes"]]
    ordered_ids.extend(
        probe["id"]
        for probe in current_snapshot["probes"]
        if probe["id"] not in baseline_probes
    )
    changed = 0
    for probe_id in ordered_ids:
        expected = baseline_probes.get(probe_id)
        actual = current_probes.get(probe_id)
        if expected == actual:
            continue
        changed += 1
        expected_lines = json.dumps(
            expected, ensure_ascii=False, indent=2, sort_keys=True
        ).splitlines()
        actual_lines = json.dumps(
            actual, ensure_ascii=False, indent=2, sort_keys=True
        ).splitlines()
        print(f"\n[探针 diff] {probe_id}")
        for line in difflib.unified_diff(
            expected_lines,
            actual_lines,
            fromfile=f"baseline/{probe_id}",
            tofile=f"current/{probe_id}",
            lineterm="",
        ):
            print(line)
    print(f"\n不一致探针数: {changed}")


def main() -> int:
    args = parse_args()
    baseline_path = args.baseline.resolve()
    snapshot, rule_details, lite_details = build_snapshot()
    current_sha256 = _snapshot_sha256(snapshot)
    _print_statistics(snapshot, current_sha256, rule_details, lite_details)

    if not baseline_path.exists():
        _assert_all_entity_types(snapshot)
        _write_baseline(baseline_path, snapshot, current_sha256)
        print(f"首次运行未找到基线，已写入: {baseline_path}")
        print("基线状态: created")
        return 0

    try:
        baseline_snapshot, baseline_sha256 = _load_baseline(baseline_path)
    except (AssertionError, json.JSONDecodeError, OSError) as exc:
        print(f"基线无效: path={baseline_path} error={exc}", file=sys.stderr)
        print("基线状态: invalid")
        return 2

    if current_sha256 != baseline_sha256:
        print(
            f"pipeline 行为与基线不一致: baseline={baseline_sha256} "
            f"current={current_sha256}",
            file=sys.stderr,
        )
        _print_probe_diffs(baseline_snapshot, snapshot)
        print("基线状态: mismatch")
        return 1

    _assert_all_entity_types(snapshot)
    print(f"pipeline 兼容检查通过: baseline={baseline_path}")
    print("基线状态: matched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
