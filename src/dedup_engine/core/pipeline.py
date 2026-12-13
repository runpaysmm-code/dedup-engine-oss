"""Pipeline."""

from __future__ import annotations

import time
from functools import partial

from dedup_engine.canonical.group_membership import group_pairs
from dedup_engine.config.matching import (
    JINA_THRESHOLD,
    V11_MIN_AGREEMENT,
    V11_MIN_FAMILIES,
    V11_SEMANTIC_NAME_THRESHOLD,
)
from dedup_engine.core.catalog_preparation import initialize_catalog
from dedup_engine.core.job_context import JobContext
from dedup_engine.core.stage_state import reset_engine
from dedup_engine.core.stages import run_stage
from dedup_engine.diagnostics.reports import save_blocking_report, save_reports
from dedup_engine.learning.filter_equivalence import (
    learn_filter_plan,
    refine_filter_plan,
)
from dedup_engine.learning.filter_validation import (
    plan_filter_correction,
    validate_filter_partitions,
)
from dedup_engine.learning.unit_anomalies import learn_unit_anomalies
from dedup_engine.matching.candidate_generation import generate_blocking_candidates
from dedup_engine.matching.semantic_values import seed_embeddings
from dedup_engine.matching.variant_resolution import rank_values


def run_pipeline(ctx: JobContext):
    if ctx.started or not vars(ctx):
        raise RuntimeError("Use a fresh JobContext for each run")
    ctx.started = True
    started = time.perf_counter()
    reset_engine(ctx)
    seed_embeddings(ctx)
    generate_blocking_candidates(ctx)
    initialize_catalog(ctx)
    print("Products:", len(ctx.products), "Candidates:", len(ctx.simple_candidate_pairs), flush=True)
    # 1. Discover incorrect filter-name groupings with the original V6 validator.
    run_stage(ctx, "FILTER_DISCOVERY", [], discover=True, token=False)
    ctx.original_partitions = plan_filter_correction(validate_filter_partitions(ctx))
    # 2. Learn trusted cross-store seeds with the V8 model guard.
    seeds = run_stage(ctx, "SEED", [], seed=True, token=False)
    ctx.seed_pairs = group_pairs(seeds)
    ctx.seed_fields = {
        pair: frozenset(row[0] for row in seeds["pair_results"][pair]["matched"])
        for pair in ctx.seed_pairs
    }
    del seeds
    learn_filter_plan(ctx)
    ctx.reference_filter_plan = list(ctx.learned_plan)
    # Recreate the learning context with the validated V12 title and variant logic.
    run_stage(ctx, "FILTER_LEARNING", [], token=True)
    refine_filter_plan(ctx)
    ctx.base_plan = list(ctx.extended_plan)
    # 3. Learn systematic unit anomalies from original seed pairs.
    run_stage(ctx, "UNIT_LEARNING", ctx.base_plan, token=True)
    learn_unit_anomalies(ctx)
    # 4. Learn any additional filter equivalences after verified unit correction.
    run_stage(ctx, "CORRECTED_LEARNING", ctx.base_plan, token=True, pint_units=True, repair=True)
    ctx.reference_filter_plan = list(ctx.base_plan)
    refine_filter_plan(ctx)
    ctx.final_plan = list(ctx.strict_plan)
    # 5. Final V13 baseline. No historical experiment results are loaded.
    baseline = run_stage(ctx, "BASELINE", ctx.final_plan, token=True, pint_units=True, repair=True)
    final = "BASELINE"
    if ctx.options.restore_historical_variants:
        run_stage(
            ctx, "HISTORICAL_VARIANT_RESTORE", ctx.final_plan, token=True, pint_units=True, repair=True
        )
        final = "HISTORICAL_VARIANT_RESTORE"
    if ctx.options.restore_historical_descriptions:
        from dedup_engine.learning.description_compatibility import learn_relations

        ctx.historical_description_relations, diagnostics = learn_relations(
            ctx.records,
            ctx.equivalence_audit,
            ctx.variant_state["signatures"],
            ctx.final_plan,
            partial(rank_values, ctx),
            name_threshold=V11_SEMANTIC_NAME_THRESHOLD,
            value_threshold=JINA_THRESHOLD,
            agreement=V11_MIN_AGREEMENT,
            min_families=V11_MIN_FAMILIES,
        )
        print("HISTORICAL_DESCRIPTION_DIAGNOSTICS", diagnostics, flush=True)
        print(
            "HISTORICAL_DESCRIPTION_RELATIONS",
            [
                (r.target, r.source, r.compatible, r.observations)
                for r in ctx.historical_description_relations
            ],
            flush=True,
        )
        run_stage(
            ctx,
            "HISTORICAL_DESCRIPTION_RESTORE",
            ctx.final_plan,
            token=True,
            pint_units=True,
            repair=True,
        )
        final = "HISTORICAL_DESCRIPTION_RESTORE"
    if ctx.options.restore_historical_numeric:
        run_stage(
            ctx, "HISTORICAL_NUMERIC_RESTORE", ctx.final_plan, token=True, pint_units=True, repair=True
        )
        final = "HISTORICAL_NUMERIC_RESTORE"
    stages = []
    if ctx.options.mode == "ablation":
        stages += [
            ("COMPOUND", {"compound": True}),
            ("TOKEN", {"compound": True, "token": True}),
            ("HIERARCHY", {"compound": True, "token": True, "hierarchy": True}),
        ]
    if ctx.options.mode in ("v14", "ablation"):
        stages.append(
            ("V14_FINAL", {"compound": True, "token": True, "hierarchy": True, "recovery": True})
        )
    for label, flags in stages:
        result = run_stage(
            ctx, label, ctx.final_plan, token=True, pint_units=True, repair=True, experimental=flags
        )
        lost = group_pairs(baseline) - group_pairs(result)
        print("Lost baseline pairs:", sorted(lost), flush=True)
        final = label
    if ctx.report_dir is not None:
        save_reports(ctx, baseline, final)
        save_blocking_report(ctx, baseline)
    ctx.final_stage = final
    print("TOTAL SECONDS:", round(time.perf_counter() - started, 3))
    return ctx.results[final]
