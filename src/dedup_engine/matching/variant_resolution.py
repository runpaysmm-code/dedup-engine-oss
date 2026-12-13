"""Variant resolution."""

from __future__ import annotations

from dedup_engine.config.matching import (
    V14_MIN_EXPRESSIONS,
    V14_MIN_FAMILIES,
    V14_MIN_PURITY,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_hierarchy_event
from dedup_engine.extraction.segmentation import segment_fragment, value_tokens
from dedup_engine.extraction.title_recovery import rank_title
from dedup_engine.matching.fragment_resolution import (
    resolve_with_margin,
    resolve_with_roles,
)


def rank_values(ctx: JobContext, f, fragment, targets):
    state = ctx.variant_state
    targets = tuple(sorted(set(targets)))
    if not targets:
        return []
    key = (f, fragment, targets)
    cache = state["rank_cache"]
    if key not in cache:
        cache[key] = list(rank_title(ctx, f, [fragment], list(targets)))
    return cache[key]


def family_ranking(ctx: JobContext, f, fragment, family):
    state = ctx.variant_state
    targets = state["family_values"].get((f, family), set())
    return rank_values(ctx, f, fragment, targets)


def resolve_family_token(ctx: JobContext, f, fragment, excluded_family):
    state = ctx.variant_state
    proposals = []
    for token in set(value_tokens(fragment)):
        evidence = state["token_evidence"].get((f, token), {})
        filtered = {}
        for value, observations in evidence.items():
            independent = {
                (family, expression) for family, expression in observations if family != excluded_family
            }
            if independent:
                filtered[value] = independent
        if not filtered:
            continue
        total = sum(len(items) for items in filtered.values())
        ordered = sorted(filtered.items(), key=lambda item: len(item[1]), reverse=True)
        value, support = ordered[0]
        purity = len(support) / total
        families = {family for family, _ in support}
        expressions = {expression for _, expression in support}
        accepted = (
            len(families) >= V14_MIN_FAMILIES
            and len(expressions) >= V14_MIN_EXPRESSIONS
            and purity >= V14_MIN_PURITY
            # Do not suppress observed contradictions.
            and len(filtered) == 1
        )
        record_hierarchy_event(
            ctx,
            "TOKEN_ANALYSIS",
            filter=f,
            fragment=fragment,
            token=token,
            proposed_value=value,
            purity=purity,
            families=sorted(families),
            expressions=sorted(expressions),
            alternatives={key: len(items) for key, items in filtered.items()},
            accepted=accepted,
        )
        if accepted:
            proposals.append(
                {
                    "value": value,
                    "method": "v14_token",
                    "token": token,
                    "purity": purity,
                    "families": sorted(families),
                    "expressions": sorted(expressions),
                }
            )
    if not proposals:
        return None
    distinct = {item["value"] for item in proposals}
    if len(distinct) != 1:
        return None
    return proposals[0]


def hierarchy_lookup(ctx: JobContext, detail, general, detail_value, excluded_family):
    state = ctx.variant_state
    observed = state["hierarchy"].get((detail, general, detail_value), {})
    candidates = {}
    for value, observations in observed.items():
        independent = {(family, pid) for family, pid in observations if family != excluded_family}
        if independent:
            candidates[value] = independent
    # A detail cannot be reduced to a general
    # value if observations disagree.
    if len(candidates) != 1:
        return None
    value, support = next(iter(candidates.items()))
    families = {family for family, _ in support}
    if len(families) < V14_MIN_FAMILIES:
        return None
    return {
        "value": value,
        "method": "v14_hierarchy",
        "detail_filter": detail,
        "detail_value": detail_value,
        "general_filter": general,
        "families": sorted(families),
        "support": sorted(pid for _, pid in support),
    }


def direct_resolution(ctx: JobContext, f, fragment, family):
    original = resolve_with_roles(ctx, f, fragment, family)
    # Never replace a successful V13 resolution.
    if original is not None:
        return original
    if not ctx.resolution_flags["compound"]:
        return None
    segments = segment_fragment(ctx, f, fragment)
    if not segments:
        return None
    proposals = []
    for segmented in segments:
        # Existing translation / semantic thresholds.
        if ctx.resolution_flags["token"]:
            candidate = resolve_with_roles(ctx, f, segmented, family)
        else:
            candidate = resolve_with_margin(ctx, f, segmented, family)
        if candidate is None and ctx.resolution_flags["token"]:
            candidate = resolve_family_token(ctx, f, segmented, family)
        local_ranking = family_ranking(ctx, f, segmented, family)
        record_hierarchy_event(
            ctx,
            "COMPOUND_RECOVERY",
            filter=f,
            original=fragment,
            segmented=segmented,
            family=family,
            resolution=candidate,
            all_family_candidates=(local_ranking),
        )
        if candidate is None:
            continue
        proposal = dict(candidate)
        proposal["original_method"] = candidate.get("method")
        proposal["method"] = "v14_compound"
        proposal["segmented"] = segmented
        proposals.append(proposal)
    # No arbitrary selection between ambiguous
    # segmentations.
    if len(proposals) != len(segments):
        return None
    values = {item["value"] for item in proposals}
    if len(values) != 1:
        return None
    return proposals[0]


def resolve_with_hierarchy(ctx: JobContext, f, fragment, excluded_family):

    state = ctx.variant_state
    if state is None:
        return resolve_with_roles(ctx, f, fragment, excluded_family)
    key = (f, fragment, excluded_family)
    cache = state["cache"]
    if key in cache:
        return cache[key]
    result = direct_resolution(ctx, f, fragment, excluded_family)
    if result is not None:
        cache[key] = result
        return result
    # Expand the existing token mechanism to
    # segmented / recovered expressions.
    if ctx.resolution_flags["token"]:
        result = resolve_family_token(ctx, f, fragment, excluded_family)
        if result is not None:
            cache[key] = result
            return result
    # Recover general values from independently
    # confirmed detailed values.
    if ctx.resolution_flags["hierarchy"]:
        proposals = []
        for detail, general in state["relations"]:
            if general != f:
                continue
            detail_result = direct_resolution(ctx, detail, fragment, excluded_family)
            if not detail_result:
                continue
            # A coarse token match cannot establish
            # an exact detailed value.
            method = detail_result.get("original_method", detail_result.get("method"))
            if method not in {"exact", "contextual", "cross_family"}:
                continue
            proposal = hierarchy_lookup(ctx, detail, general, detail_result["value"], excluded_family)
            record_hierarchy_event(
                ctx,
                "HIERARCHY_RECOVERY",
                fragment=fragment,
                detail=detail_result,
                general_filter=general,
                proposal=proposal,
                family=excluded_family,
            )
            if proposal:
                proposals.append(proposal)
        values = {item["value"] for item in proposals}
        if len(values) == 1:
            result = proposals[0]
    cache[key] = result
    return result
