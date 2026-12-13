"""Variant review."""

from __future__ import annotations

import logging

from dedup_engine.config.matching import JINA_MARGIN, JINA_THRESHOLD
from dedup_engine.core.job_context import JobContext


def record_title_event(ctx: JobContext, section, **data):
    if ctx.options.trace_titles:
        ctx.title_events[section].append(data)


def reject(ctx: JobContext, reason, **data):
    ctx.title_rejections[reason] += 1
    record_title_event(ctx, "REJECTIONS", reason=reason, **data)


def hierarchy_rejection(ctx: JobContext, a, b, item, source_f, reason):
    reject(
        ctx,
        "hierarchy:" + reason,
        pair=(a, b),
        item=repr(item),
        source_filter=source_f,
    )


def bridge_diagnostics(ctx: JobContext, base, patterns, aliases):
    raw_values = base.raw_values
    families = base.product_families
    for (pid, source_f), info in sorted(ctx.title_rankings.items()):
        if not info["global"]:
            continue
        score, detail, fragment = info["global"][0]
        gap = info["global_gap"]
        if score < JINA_THRESHOLD or gap is None or gap < JINA_MARGIN:
            continue
        detail = aliases.get((source_f, detail), detail)
        for (f, target_f), rows in patterns.items():
            if f != source_f:
                continue
            source_rows = [
                (other, general) for other, value, general in rows if other != pid and value == detail
            ]
            global_mapping = {general for other, general in source_rows}
            local_mapping = {
                general
                for other, general in source_rows
                if (families.get(other, set()) & families.get(pid, set()))
            }
            local_catalog = {
                aliases.get((target_f, value), value)
                for other, other_families in families.items()
                if (other_families & families.get(pid, set()))
                for value in raw_values.get(other, {}).get(target_f, set())
            }
            possible = local_mapping if local_mapping else global_mapping
            if len(possible) != 1:
                status = "missing_or_conflicting_mapping"
            elif not possible <= local_catalog:
                status = "outside_local_catalog"
            elif not local_mapping:
                status = "global_only_needs_validation"
            else:
                status = "local_bridge_supported"
            # Diagnostic only:
            # never reconstruct a detailed variant
            # from a generic many-to-one mapping.
            record_title_event(
                ctx,
                "SEMANTIC BRIDGE",
                pid=pid,
                source_filter=source_f,
                target_filter=target_f,
                fragment=fragment,
                global_detail=detail,
                cosine=score,
                gap=gap,
                local_mapping=sorted(local_mapping),
                global_mapping=sorted(global_mapping),
                local_catalog=sorted(local_catalog),
                status=status,
            )


def job_diagnostics(ctx: JobContext, base):
    families = base.product_families
    for pid in range(len(ctx.products)):
        product_family = families.get(pid, set())
        if not product_family:
            record_title_event(
                ctx,
                "SEMANTIC JOB COVERAGE",
                pid=pid,
                title=ctx.products[pid].get("title"),
                status="no_learned_family",
                jobs=[f for other, f in ctx.title_jobs if other == pid],
            )
            continue
        required = {f for family in product_family for f in base.family_variants.get(family, set())}
        for f in sorted(required):
            raw = base.raw_values.get(pid, {}).get(f, set())
            evidence = base.get_evidence(pid, f)
            has_job = (pid, f) in ctx.title_jobs
            if evidence and not has_job:
                status = "evidence_available_without_job"
            elif not evidence and not has_job:
                status = "missing_evidence_no_job"
            elif evidence:
                status = "job_with_evidence"
            else:
                status = "job_unresolved"
            record_title_event(
                ctx,
                "SEMANTIC JOB COVERAGE",
                pid=pid,
                title=ctx.products[pid].get("title"),
                families=sorted(product_family),
                filter=f,
                raw=sorted(raw),
                evidence=sorted(evidence),
                has_job=has_job,
                status=status,
            )


def record_event(ctx: JobContext, section, **data):
    if ctx.report_dir is not None and ctx.options.unmatched_reports:
        ctx.evidence["events"][section].append(data)


def record_hierarchy_event(ctx: JobContext, section, **data):
    ctx.hierarchy_events[ctx.resolution_stage["label"]].append({"section": section, **data})


def trace(*args):
    if logging.getLogger(__name__).isEnabledFor(logging.DEBUG):
        logging.getLogger(__name__).debug(" ".join(map(str, args)))
