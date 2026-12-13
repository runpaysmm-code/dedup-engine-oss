"""Filter mapping."""

from __future__ import annotations

import copy
from collections import Counter
from decimal import Decimal

from dedup_engine.config.global_config import (
    BRAND_SPEC_KEYS,
    MODEL_SPEC_KEYS,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import trace
from dedup_engine.learning.filter_validation import partition_names
from dedup_engine.learning.observed_units import parse_quantity
from dedup_engine.learning.unit_anomalies import quantity_context
from dedup_engine.normalization.frequency import (
    format_frequency,
    original_frequency,
    parse_frequency,
)
from dedup_engine.normalization.specification_values import (
    context_normalize,
    filter_unit,
)


def capture_before_mapping(ctx: JobContext):
    ctx.mapping_trace.clear()
    ctx.mapping_trace["before"] = [
        {
            "pid": r["pid"],
            "name": r["name"],
            "raw_name": r.get("raw_name"),
            "raw_value": r.get("raw_value"),
            "value": r.get("value"),
        }
        for r in ctx.records
    ]
    ctx.mapping_trace["hook_executed"] = False


def normalize_mapped_records(ctx: JobContext):
    before = ctx.mapping_trace["before"]
    assert len(before) == len(ctx.records)
    stage = ctx.stage["name"]
    for index, record in enumerate(ctx.records):
        if record["boolean"]:
            continue
        previous = before[index]
        assert previous["pid"] == record["pid"]
        assert previous["name"] == record["name"]
        current = record["value"]
        current_hz = parse_frequency(current)
        original_hz, evidence = original_frequency(record)
        if current_hz is None and original_hz is None:
            continue
        hints = {filter_unit(name) for name in ctx.name_members[record["filter"]] if filter_unit(name)}
        expected = format_frequency(original_hz) if original_hz is not None else None
        factor = current_hz / original_hz if (current_hz is not None and original_hz) else None
        action = "unchanged"
        if original_hz is None:
            action = "unverified_original_unit"
        elif current_hz != original_hz:
            action = "normalization_mismatch"
            if ctx.stage["numeric"] and factor == Decimal("1000000000"):
                record["value"] = expected
                action = "verified_repair"
        event = {
            "pid": record["pid"],
            "store": ctx.stores[record["pid"]],
            "filter": record["filter"],
            "raw_name": record.get("raw_name"),
            "raw_value": record.get("raw_value"),
            "before_mapping": previous["value"],
            "after_mapping": current,
            "unit_hints": sorted(hints),
            "expected": expected,
            "factor": str(factor),
            "evidence": evidence,
            "final_value": record["value"],
            "action": action,
        }
        # Trace the original normalizer as well.
        try:
            raw = record.get("raw_value")
            if isinstance(raw, str):
                event["normalize_raw"] = context_normalize(raw)
                if len(hints) == 1:
                    event["normalize_with_hint"] = context_normalize(raw, next(iter(hints)))
        except Exception as error:
            event["trace_error"] = repr(error)
        ctx.numeric_events[stage].append(event)
    ctx.mapping_trace["hook_executed"] = True
    trace("NUMERIC TRACE:", stage, dict(Counter(event["action"] for event in ctx.numeric_events[stage])))


def apply_filter_plan(ctx: JobContext, *args, **kwargs):
    result = partition_names(ctx, *args, **kwargs)
    # Keep the original V7 separations, while
    # allowing independently validated additions.
    expected_partitions = copy.deepcopy(ctx.original_partitions)
    for target, source in ctx.stage["plan"]:
        assert target in ctx.name_members
        assert source in ctx.name_members
        assert target[0] == source[0]
        target_names = set(ctx.name_members[target])
        source_names = set(ctx.name_members[source])
        # Never reunite distinct V7 partitions.
        for old_f, partitions in expected_partitions.items():
            if old_f[0] != target[0]:
                continue
            target_groups = [i for i, group in enumerate(partitions) if set(group) & target_names]
            source_groups = [i for i, group in enumerate(partitions) if set(group) & source_names]
            if target_groups and source_groups:
                assert target_groups == source_groups, ("Forbidden V7 partition merge", target, source)
        for name in source_names:
            ctx.name_map[(source[0], name)] = target[1]
        ctx.name_members[target].update(source_names)
        del ctx.name_members[source]
        # Update the expected partition membership
        # used by the existing V7 assertions.
        for old_f, partitions in expected_partitions.items():
            if old_f[0] != target[0]:
                continue
            for group in partitions:
                if set(group) & target_names:
                    group.update(source_names)
                elif set(group) & source_names:
                    group.update(target_names)
        trace(
            "FILTER MERGE:", source, "->", target, "Expected members:", sorted(ctx.name_members[target])
        )
    # Rebind only inside the isolated runner.
    # The original V7 plan is not mutated.
    ctx.filter_partitions = expected_partitions
    capture_before_mapping(ctx)
    return result


def validate_rebuilt_indexes(ctx: JobContext):
    assert ctx.mapping_trace.get("hook_executed"), "Numeric hook was not executed"
    for record in ctx.records:
        expected = (record["cat"], ctx.name_map[(record["cat"], record["name"])])
        assert record["filter"] == expected
        assert record["name"] in ctx.name_members[expected]
    # Validate the original separation constraints.
    for old_f, partitions in ctx.original_partitions.items():
        representatives = []
        for group in partitions:
            mapped = {ctx.name_map[(old_f[0], name)] for name in group}
            assert len(mapped) == 1
            representatives.append(next(iter(mapped)))
        assert len(representatives) == len(set(representatives)), "Original V7 separation was lost"
    for target, source in ctx.stage["plan"]:
        assert target in ctx.name_members
        assert source not in ctx.name_members
        assert target in ctx.values_by_filter
        assert source not in ctx.values_by_filter
    # Verify repaired values reached the value index.
    for event in ctx.numeric_events[ctx.stage["name"]]:
        if event["action"] != "verified_repair":
            continue
        f = event["filter"]
        value = event["final_value"]
        assert value in ctx.values_by_filter[f]
        assert event["pid"] in (ctx.value_presence[(f, value)])
    trace("INDEX INTEGRITY:", ctx.stage["name"], "PASSED")


def correct_mapped_records(ctx: JobContext):
    normalize_mapped_records(ctx)
    if not ctx.unit_flags["repair"]:
        return
    stage = ctx.stage["name"]
    for record in ctx.records:
        if record["boolean"] or record.get("name") in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS:
            continue
        raw = parse_quantity(ctx, record.get("raw_value"))
        if not raw:
            continue
        context = quantity_context(ctx, record, raw["unit"])
        rule = ctx.unit_rules.get(context)
        if not rule:
            continue
        reference = ctx.unit_profiles[rule["target"]]
        possible_values = reference.get(raw["number"], set())
        # Require the same numerical magnitude
        # to be observed in the reference catalog.
        if len(possible_values) != 1:
            ctx.unresolved_units[stage].append(
                {
                    "pid": record["pid"],
                    "title": ctx.products[record["pid"]]["title"],
                    "raw": record.get("raw_value"),
                    "context": context,
                    "reason": "reference_value_unverified",
                    "possible_values": sorted(possible_values),
                }
            )
            continue
        corrected = next(iter(possible_values))
        if corrected == record["value"]:
            continue
        event = {
            "pid": record["pid"],
            "title": ctx.products[record["pid"]]["title"],
            "filter": record["filter"],
            "raw_value": record.get("raw_value"),
            "before": record["value"],
            "after": corrected,
            "rule": context,
        }
        # Preserve raw_value permanently.
        # Modify only the experimental normalized value.
        record["value"] = corrected
        ctx.unit_corrections[stage].append(event)
    trace("UNIT CORRECTIONS:", stage, len(ctx.unit_corrections[stage]))


def verify_corrections(ctx: JobContext):
    validate_rebuilt_indexes(ctx)
    for event in ctx.unit_corrections[ctx.stage["name"]]:
        f = event["filter"]
        value = event["after"]
        assert value in ctx.values_by_filter[f]
        assert event["pid"] in (ctx.value_presence[(f, value)])
