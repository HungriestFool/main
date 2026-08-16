"""Detect silent candidate/routing changes after backend pipeline updates.

The baseline is intentionally small and deterministic.  It fingerprints the
observable rule + NER-LITE merge result and routed intervals without including
random span ids or timing fields.

【两个阈值】
settings.ner_threshold = 0.70 (config.py) —— NER 输出低于此分直接丢弃
0.82 —— 硬编码在 recognizers.py:61，accepted/pending 的分界
后者决定哪些 span 会作为候选进入大模型（verify_with_llm 只取 pending 或 conflict），
是本层输入分布最关键的数字。它不在 config 里，改动不会体现在配置 diff 上，
本探针通过记录每个 span 的 status 间接覆盖。

【已知边界】
基线在 ner_enabled=False 下采集。阶段 3 开启真实 NER 后探针必然报不一致，
那是预期行为，需要重新采集基线。
探针覆盖 NER 的配置（模型名/开关/阈值），不覆盖 NER 模型本身的行为——
加载 xlm-roberta 会让秒级探针变成分钟级，不划算。

Usage:
    python finetune/scripts/check_pipeline_compat.py
    python finetune/scripts/check_pipeline_compat.py --baseline <path>
    python finetune/scripts/check_pipeline_compat.py --update-baseline

标准上游故障注入验证（backend 改动只允许临时存在，绝不能提交）：
    1. 先运行本脚本，确认当前基线通过。
    2. 临时把 backend/app/recognizers.py 中 ADDRESS_PATTERN 的分数
       从 0.91 改为 0.90。
    3. 再运行本脚本，必须退出码为 1，且 address_overlap 的 diff 显示
       ADDRESS span 分数变化。
    4. 运行 git checkout -- backend/app/recognizers.py 还原。
    5. 用 git status --short -- backend/ 确认无残留，再运行本脚本，必须通过。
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

from app import recognizers as recognizers_module  # noqa: E402
from app.config import settings  # noqa: E402
from app.llm_adapter import routed_context  # noqa: E402
from app.recognizers import (  # noqa: E402
    detect_lite_ner_spans,
    detect_rule_spans,
    merge_spans,
)
from app.schemas import EntityType, Strategy  # noqa: E402

DEFAULT_BASELINE = REPO_ROOT / "finetune" / "manifests" / "pipeline_baseline.json"
BASELINE_SCHEMA_VERSION = 2
ROUTED_LINE_PATTERN = re.compile(r"\[(\d+):(\d+)\] (.*)", re.S)

RULE_PATTERN_NAMES = (
    "EMAIL_PATTERN",
    "PHONE_MOBILE_PATTERN",
    "PHONE_INTL_OR_LANDLINE_PATTERN",
    "ID_CARD_PATTERN",
    "PASSPORT_PATTERN",
    "BANK_CARD_PATTERN",
)

# group/type 与 detect_lite_ner_spans 的真实输出做交叉断言；上游改动不会静默绕过。
LITE_PATTERN_SPECS = (
    (
        "CN_ORG_CONTEXT_PATTERN",
        recognizers_module.CN_ORG_CONTEXT_PATTERN,
        EntityType.ORG,
        1,
    ),
    ("CN_ORG_PATTERN", recognizers_module.CN_ORG_PATTERN, EntityType.ORG, 1),
    ("EN_ORG_PATTERN", recognizers_module.EN_ORG_PATTERN, EntityType.ORG, 1),
    ("ADDRESS_PATTERN", recognizers_module.ADDRESS_PATTERN, EntityType.ADDRESS, 0),
    (
        "LOCATION_PATTERN",
        recognizers_module.LOCATION_PATTERN,
        EntityType.LOCATION,
        0,
    ),
    ("CN_PERSON_PATTERN", recognizers_module.CN_PERSON_PATTERN, EntityType.PERSON, 1),
    ("EN_PERSON_PATTERN", recognizers_module.EN_PERSON_PATTERN, EntityType.PERSON, 1),
)
PATTERN_NAMES = RULE_PATTERN_NAMES + tuple(item[0] for item in LITE_PATTERN_SPECS)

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
        "text": "Dr. Alice Morgan works at Northbridge University in London.",
    },
    {"id": "custom_keyword", "text": "项目代号是ORION-7，请勿公开。"},
    {"id": "mixed_latin", "text": "清华大学发布 Alpha Beta。"},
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
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="显式接受当前结果并覆盖基线；普通不一致绝不自动更新",
    )
    return parser.parse_args()


def _normalize_score(score: float | None) -> float | None:
    return None if score is None else round(score, 6)


def _span_signature(span: Any) -> tuple[int, int, str, str]:
    return span.start, span.end, span.text, span.entity_type.value


def _lite_matches(text: str) -> tuple[Counter[str], Counter[tuple[int, int, str, str]]]:
    coverage: Counter[str] = Counter()
    expected: Counter[tuple[int, int, str, str]] = Counter()
    for name, regex, entity_type, group in LITE_PATTERN_SPECS:
        for match in regex.finditer(text):
            value = match.group(group)
            if regex is recognizers_module.CN_ORG_PATTERN and any(
                marker in value
                for marker in (
                    "就读于",
                    "任职于",
                    "来自",
                    "工作于",
                    "毕业于",
                    "供职于",
                    "隶属于",
                )
            ):
                continue
            if (
                entity_type == EntityType.PERSON
                and regex is recognizers_module.EN_PERSON_PATTERN
                and value.casefold().endswith(
                    (
                        " university",
                        " college",
                        " hospital",
                        " institute",
                        " company",
                        " corporation",
                    )
                )
            ):
                continue
            start, end = match.span(group)
            coverage[name] += 1
            expected[(start, end, value, entity_type.value)] += 1
    return coverage, expected


def _measure_pattern_coverage() -> dict[str, int]:
    patterns = recognizers_module.PATTERNS
    assert len(patterns) == len(RULE_PATTERN_NAMES), (
        "结构化 pattern 清单变化，需要登记探针名: "
        f"actual={len(patterns)} registered={len(RULE_PATTERN_NAMES)}"
    )
    actual_named = {
        name
        for name, value in vars(recognizers_module).items()
        if name.endswith("_PATTERN") and isinstance(value, re.Pattern)
    }
    registered_named = {item[0] for item in LITE_PATTERN_SPECS}
    assert actual_named == registered_named, (
        "NER-LITE 命名 pattern 清单变化，需要登记覆盖规则: "
        f"actual={sorted(actual_named)} registered={sorted(registered_named)}"
    )

    coverage: Counter[str] = Counter()
    enabled_types = set(EntityType)
    for probe in PROBES:
        text = probe["text"]
        expected_rule: Counter[tuple[int, int, str, str]] = Counter()
        for name, spec in zip(RULE_PATTERN_NAMES, patterns, strict=True):
            for match in spec.regex.finditer(text):
                raw = match.group(0)
                if spec.validator and not spec.validator(raw):
                    continue
                coverage[name] += 1
                expected_rule[
                    (match.start(), match.end(), raw, spec.entity_type.value)
                ] += 1
        actual_rule_spans, _ = detect_rule_spans(
            text,
            Strategy.MASK,
            custom_rules=None,
            enabled_types=enabled_types,
        )
        actual_rule = Counter(_span_signature(span) for span in actual_rule_spans)
        assert expected_rule == actual_rule, (
            f"结构化 pattern 归因与真实输出不一致: id={probe['id']} "
            f"expected={expected_rule} actual={actual_rule}"
        )

        lite_coverage, expected_lite = _lite_matches(text)
        coverage.update(lite_coverage)
        actual_lite_spans, _ = detect_lite_ner_spans(
            text,
            Strategy.MASK,
            enabled_types=enabled_types,
            language="auto",
        )
        actual_lite = Counter(_span_signature(span) for span in actual_lite_spans)
        assert expected_lite == actual_lite, (
            f"NER-LITE pattern 归因与真实输出不一致: id={probe['id']} "
            f"expected={expected_lite} actual={actual_lite}"
        )

    ordered = {name: coverage[name] for name in PATTERN_NAMES}
    for name, count in ordered.items():
        assert count >= 1, f"命名 pattern 未被探针覆盖: pattern={name} count={count}"
    return ordered


def _ner_adapter_identity(lite_details: list[str]) -> dict[str, Any]:
    # pipeline 在真实适配器 skipped 时对外暴露 lite_trace，这就是秒级降级层标识。
    if hasattr(settings, "ner_score_threshold"):
        threshold_source = "ner_score_threshold"
    else:
        threshold_source = "ner_threshold"
        assert hasattr(settings, threshold_source), (
            "后端没有 NER 分数阈值配置: "
            f"available={sorted(name for name in dir(settings) if name.startswith('ner_'))}"
        )
    threshold = getattr(settings, threshold_source)
    fallback_details = sorted(set(lite_details))
    assert fallback_details, f"NER 降级层 trace.detail 为空: details={lite_details}"
    return {
        "ner_model": settings.ner_model,
        "ner_enabled": settings.ner_enabled,
        "ner_score_threshold": threshold,
        "ner_score_threshold_source": threshold_source,
        "fallback_trace_status": "done",
        "fallback_trace_detail": fallback_details,
    }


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


def build_snapshot() -> tuple[dict[str, Any], list[str]]:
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
    pattern_coverage = _measure_pattern_coverage()
    return (
        {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "upstream_identity": _ner_adapter_identity(lite_details),
            "pattern_coverage": pattern_coverage,
            "probes": probe_results,
        },
        rule_details,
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
    snapshot: dict[str, Any], sha256: str, rule_details: list[str]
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
    upstream_identity = snapshot["upstream_identity"]
    print(f"探针数: {len(probes)}")
    print(f"候选总数: {len(candidates)}")
    print(f"空候选探针: {empty}/{len(probes)}")
    print(f"按 entity_type: {entity_types}")
    print(f"按 status: {statuses}")
    print(f"按 conflict: {conflicts}")
    print(f"路由区间总数: {routed_count}")
    print("pattern 命中数:")
    for name, count in snapshot["pattern_coverage"].items():
        print(f"  {name}: {count}")
    print(f"settings.ner_model: {upstream_identity['ner_model']}")
    print(f"settings.ner_enabled: {upstream_identity['ner_enabled']}")
    print(
        "settings.ner_score_threshold: "
        f"{upstream_identity['ner_score_threshold']} "
        f"(source={upstream_identity['ner_score_threshold_source']})"
    )
    print("rule trace.status: done")
    print(f"rule trace.detail: {sorted(set(rule_details))}")
    print(
        "NER-LITE trace.status: "
        f"{upstream_identity['fallback_trace_status']}"
    )
    print(
        "NER-LITE trace.detail: "
        f"{upstream_identity['fallback_trace_detail']}"
    )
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
        "upstream_identity": snapshot["upstream_identity"],
        "pattern_coverage": snapshot["pattern_coverage"],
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
    upstream_identity = baseline.get("upstream_identity")
    assert isinstance(upstream_identity, dict), (
        "基线 upstream_identity 必须是对象: "
        f"actual={type(upstream_identity).__name__}"
    )
    pattern_coverage = baseline.get("pattern_coverage")
    assert isinstance(pattern_coverage, dict), (
        "基线 pattern_coverage 必须是对象: "
        f"actual={type(pattern_coverage).__name__}"
    )
    probe_ids = [probe.get("id") for probe in probes if isinstance(probe, dict)]
    assert len(probe_ids) == len(probes), (
        f"基线 probe 项必须是对象: valid={len(probe_ids)} total={len(probes)}"
    )
    assert len(probe_ids) == len(set(probe_ids)), f"基线 probe id 重复: ids={probe_ids}"
    snapshot = {
        "schema_version": baseline["schema_version"],
        "upstream_identity": upstream_identity,
        "pattern_coverage": pattern_coverage,
        "probes": probes,
    }
    stored_sha256 = baseline.get("sha256")
    actual_sha256 = _snapshot_sha256(snapshot)
    assert stored_sha256 == actual_sha256, (
        f"基线自身 sha256 错误: stored={stored_sha256!r} actual={actual_sha256}"
    )
    return snapshot, stored_sha256


def _print_json_diff(label: str, expected: Any, actual: Any) -> None:
    expected_lines = json.dumps(
        expected, ensure_ascii=False, indent=2, sort_keys=True
    ).splitlines()
    actual_lines = json.dumps(
        actual, ensure_ascii=False, indent=2, sort_keys=True
    ).splitlines()
    for line in difflib.unified_diff(
        expected_lines,
        actual_lines,
        fromfile=f"baseline/{label}",
        tofile=f"current/{label}",
        lineterm="",
    ):
        print(line)


def _print_snapshot_diffs(
    baseline_snapshot: dict[str, Any], current_snapshot: dict[str, Any]
) -> None:
    changed_metadata = 0
    for field in ("upstream_identity", "pattern_coverage"):
        expected = baseline_snapshot[field]
        actual = current_snapshot[field]
        if expected == actual:
            continue
        changed_metadata += 1
        print(f"\n[元数据 diff] {field}")
        _print_json_diff(field, expected, actual)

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
        print(f"\n[探针 diff] {probe_id}")
        _print_json_diff(probe_id, expected, actual)
    print(f"\n不一致元数据数: {changed_metadata}")
    print(f"不一致探针数: {changed}")


def main() -> int:
    args = parse_args()
    baseline_path = args.baseline.resolve()
    snapshot, rule_details = build_snapshot()
    current_sha256 = _snapshot_sha256(snapshot)
    _print_statistics(snapshot, current_sha256, rule_details)

    if args.update_baseline:
        _assert_all_entity_types(snapshot)
        _write_baseline(baseline_path, snapshot, current_sha256)
        print(f"已显式更新基线: {baseline_path}")
        print("基线状态: updated")
        return 0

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
        _print_snapshot_diffs(baseline_snapshot, snapshot)
        print("基线状态: mismatch")
        return 1

    _assert_all_entity_types(snapshot)
    print(f"pipeline 兼容检查通过: baseline={baseline_path}")
    print("基线状态: matched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
