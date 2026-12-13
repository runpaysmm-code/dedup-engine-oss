"""Stages."""

from __future__ import annotations

import copy
import time
from collections import Counter, defaultdict

from dedup_engine.canonical.group_membership import group_pairs
from dedup_engine.config.matching import JINA_THRESHOLD
from dedup_engine.core.catalog_preparation import prepare_catalog
from dedup_engine.core.job_context import JobContext
from dedup_engine.core.stage_state import reset_audits
from dedup_engine.diagnostics.hierarchy import export_hierarchy
from dedup_engine.learning.filter_mapping import verify_corrections
from dedup_engine.learning.observed_units import learn_title_units
from dedup_engine.matching.deduplication import run_deduplication
from dedup_engine.matching.model_contrast import build_coverage_index


def run_stage(
    ctx: JobContext,
    label,
    plan,
    *,
    seed=False,
    discover=False,
    token=True,
    pint_units=False,
    repair=False,
    experimental=None,
):
    print("\nSTAGE:", label, flush=True)
    started = time.perf_counter()
    ctx.resolution_stage["label"] = label
    ctx.resolution_flags.update({k: False for k in ctx.resolution_flags})
    if experimental:
        ctx.resolution_flags.update(experimental)
    ctx.unit_flags.update(pint=pint_units, repair=repair)
    ctx.stage.update(name=label, plan=list(plan), token=token, validated_units=True)
    ctx.filter_stage["clean"] = not (seed or discover)
    ctx.filter_partitions = copy.deepcopy(ctx.original_partitions)
    ctx.seed = seed
    ctx.discover = discover
    ctx.experimental = bool(experimental)
    ctx.extended_variants = bool(experimental) or label.startswith("HISTORICAL_")
    reset_audits(ctx)
    prepare_catalog(ctx)
    verify_corrections(ctx)
    ctx.evidence = {
        "attributes": build_coverage_index(ctx),
        "coverage_data": [],
        "events": defaultdict(list),
    }
    ctx.comparison_options = {"coverage": 0.0, "model": not discover, "alias": not (seed or discover)}
    ctx.variant_mode = {"variant": not (seed or discover), "model_extension": not (seed or discover)}
    if not (seed or discover):
        learn_title_units(ctx)
    result = run_deduplication(ctx, JINA_THRESHOLD)
    assert len(result["pair_results"]) == len(ctx.simple_candidate_pairs)
    for pair in group_pairs(result):
        assert result["pair_results"][pair]["status"] == "eligible", pair
    mapped = [pid for group in result["approved_groups"] for pid in group]
    assert len(mapped) == len(set(mapped)), "Duplicate product in merged groups"
    for group in result["approved_groups"]:
        assert len({ctx.stores[pid] for pid in group}) == len(group), "Same-store merge"
    ctx.evidence["elapsed"] = time.perf_counter() - started
    ctx.evidence["config"] = dict(ctx.comparison_options)
    if ctx.report_dir is not None:
        ctx.stage_metrics[label] = {
            "pairs": group_pairs(result),
            "stats": result["stats"],
            "statuses": dict(Counter(x["status"] for x in result["pair_results"].values())),
        }
    if label == "BASELINE" or label.startswith("HISTORICAL_") or experimental:
        ctx.results[label] = result
    print(dict(result["stats"]), "Seconds:", round(ctx.evidence["elapsed"], 3), flush=True)
    if experimental and ctx.resolution_flags["hierarchy"]:
        export_hierarchy(ctx)
    return result
