"""Hierarchy evidence."""

from __future__ import annotations

from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_title_event


def local_hierarchy(
    ctx: JobContext,
    rows,
    product_families,
    shared_families,
    a,
    b,
    x,
    y,
    global_observed,
    source_f,
    target_f,
):
    local_observed = {
        general
        for pid, detail, general in rows
        if pid not in {a, b} and detail == x and (product_families[pid] & shared_families)
    }
    global_observed = set(global_observed)
    # A contradiction inside the same family
    # remains a mandatory rejection.
    if local_observed and local_observed != {y}:
        observed = local_observed
        blocked = True
        reason = "local_family_conflict"
    elif local_observed == {y}:
        observed = local_observed
        blocked = False
        reason = "local_family_support"
    elif global_observed == {y}:
        observed = global_observed
        blocked = False
        reason = "consistent_global_support"
    else:
        # No independent local mapping:
        # use structural redundancy only.
        #
        # The original V5 code subsequently requires
        # exact detailed-value evidence in both titles.
        observed = set()
        blocked = False
        reason = "require_exact_structural_evidence"
    record_title_event(
        ctx,
        "FAMILY HIERARCHY",
        pair=(a, b),
        source_filter=source_f,
        target_filter=target_f,
        detail=x,
        general=y,
        global_observed=sorted(global_observed),
        local_observed=sorted(local_observed),
        reason=reason,
        blocked=blocked,
    )
    return observed, blocked
