"""Hierarchy."""

from __future__ import annotations

from dedup_engine.config.matching import V14_MIN_FAMILIES
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_hierarchy_event
from dedup_engine.extraction.segmentation import value_tokens
from dedup_engine.matching.variant_resolution import rank_values, resolve_with_hierarchy


def export_hierarchy(ctx: JobContext):
    state = ctx.variant_state
    if state is None:
        return
    label = ctx.resolution_stage["label"]
    original = state["original"]
    for pid, tail in original.get("tails", {}).items():
        signature = state["signatures"].get(pid, {})
        if not signature.get("known"):
            continue
        family = signature["anchor"]
        fragment = tail.get("fragment", "")
        if not fragment:
            continue
        for detail, general in sorted(state["relations"]):
            if ctx.categories[pid] != detail[0]:
                continue
            detail_result = resolve_with_hierarchy(ctx, detail, fragment, family)
            general_result = resolve_with_hierarchy(ctx, general, fragment, family)
            existing_detail = state["raw"].get(pid, {}).get(detail, set())
            existing_general = state["raw"].get(pid, {}).get(general, set())
            ctx.hierarchy_exports[label].append(
                {
                    "pid": pid,
                    "title": ctx.products[pid]["title"],
                    "family": family,
                    "original_fragment": fragment,
                    "detail_filter": detail,
                    "general_filter": general,
                    "original_detail": sorted(existing_detail),
                    "original_general": sorted(existing_general),
                    "detail_proposal": detail_result,
                    "general_proposal": general_result,
                }
            )
    # Discover possible broader display labels
    # without collapsing the existing values.
    general_filters = {general for _, general in state["relations"]}
    for f in general_filters:
        values = {
            value
            for (filter_key, value) in state["value_families"]
            if filter_key == f and isinstance(value, str)
        }
        for child in sorted(values):
            child_tokens = set(value_tokens(child))
            if len(child_tokens) < 2:
                continue
            families = state["value_families"][(f, child)]
            if len(families) < V14_MIN_FAMILIES:
                continue
            parents = [
                parent
                for parent in values
                if parent != child and len(value_tokens(parent)) == 1 and parent in child_tokens
            ]
            if not parents:
                continue
            ranked = rank_values(ctx, f, child, parents)
            record_hierarchy_event(
                ctx,
                "DISPLAY_PARENT_PROPOSAL",
                filter=f,
                original_value=child,
                candidate_parents=ranked,
                families=sorted(families),
                automatic_merge=False,
                reason=("display_hierarchy_only"),
            )
