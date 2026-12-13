"""Fragment resolution."""

from __future__ import annotations

from dedup_engine.config.matching import (
    JINA_MARGIN,
    JINA_THRESHOLD,
    V10_VARIANT_MIN_FAMILIES,
    V12_TOKEN_MIN_EXPRESSIONS,
    V12_TOKEN_MIN_FAMILIES,
    V12_TOKEN_MIN_PURITY,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event
from dedup_engine.extraction.segmentation import normalized_tokens
from dedup_engine.extraction.title_recovery import rank_title


def resolve_by_similarity(ctx: JobContext, f, fragment, excluded_family):
    data = ctx.evidence["v10_variant"]
    global_values = data["global_values"][f]
    if len(global_values) < 2:
        return None
    # Exact original value.
    if fragment in global_values:
        return {"value": fragment, "method": "exact", "score": 1.0}
    # Cross-family evidence.
    # Exclude the family currently compared.
    learned = data["learned_aliases"].get((f, fragment), {})
    support = {value: families - {excluded_family} for value, families in learned.items()}
    supported = {value: families for value, families in support.items() if families}
    if len(supported) == 1:
        value, families = next(iter(supported.items()))
        if len(families) >= V10_VARIANT_MIN_FAMILIES:
            return {"value": value, "method": "cross_family", "support": sorted(families)}
    if len(supported) > 1:
        return None
    # Contextual Jina fallback.
    key = (f, fragment)
    cache = data["rank_cache"]
    if key not in cache:
        cache[key] = rank_title(ctx, f, [fragment], sorted(global_values))
    ranked = cache[key]
    if len(ranked) < 2:
        return None
    score, value, _ = ranked[0]
    margin = score - ranked[1][0]
    if score < JINA_THRESHOLD or margin < JINA_MARGIN:
        return None
    return {"value": value, "method": "contextual", "score": score, "margin": margin}


def resolve_with_margin(ctx: JobContext, f, fragment, excluded_family):
    result = resolve_by_similarity(ctx, f, fragment, excluded_family)
    data = ctx.evidence.get("v10_variant", {})
    ranking = data.get("rank_cache", {}).get((f, fragment), [])
    record_event(
        ctx,
        "V11 FRAGMENT RESOLUTION",
        filter=f,
        fragment=fragment,
        excluded_family=excluded_family,
        resolution=result,
        top_candidates=ranking[:5],
    )
    return result


def resolve_token_role(ctx: JobContext, f, fragment, excluded_family):
    data = ctx.evidence.get("v10_variant", {})
    evidence_index = data.get("v12_token_evidence", {})
    proposals = []
    tokens = normalized_tokens(fragment)
    for token in tokens:
        mapping = evidence_index.get((f, token), {})
        independent = {
            value: {
                (family, expression) for family, expression in observations if family != excluded_family
            }
            for value, observations in mapping.items()
        }
        independent = {
            value: observations for value, observations in independent.items() if observations
        }
        if not independent:
            continue
        ordered = sorted(independent.items(), key=lambda item: (-len(item[1]), item[0]))
        value, support = ordered[0]
        total = sum(len(observations) for observations in independent.values())
        purity = len(support) / total
        families = {family for family, expression in support}
        expressions = {expression for family, expression in support}
        accepted = (
            len(independent) == 1
            and len(families) >= V12_TOKEN_MIN_FAMILIES
            and len(expressions) >= V12_TOKEN_MIN_EXPRESSIONS
            and purity >= V12_TOKEN_MIN_PURITY
        )
        record_event(
            ctx,
            "V12 TOKEN DECISION",
            filter=f,
            fragment=fragment,
            token=token,
            proposed_value=value,
            purity=purity,
            families=sorted(families),
            expressions=sorted(expressions),
            accepted=accepted,
        )
        if accepted:
            proposals.append(
                {
                    "value": value,
                    "method": "learned_semantic_token",
                    "token": token,
                    "purity": purity,
                    "families": sorted(families),
                    "expressions": sorted(expressions),
                }
            )
    if not proposals:
        return None
    values = {proposal["value"] for proposal in proposals}
    # Multiple conflicting informative tokens
    # must not produce a forced resolution.
    if len(values) != 1:
        record_event(ctx, "V12 TOKEN CONFLICT", filter=f, fragment=fragment, proposals=proposals)
        return None
    selected = max(proposals, key=lambda item: len(item["families"]))
    return selected


def resolve_with_roles(ctx: JobContext, f, fragment, excluded_family):
    # Preserve the existing complete-expression
    # resolver as the first choice.
    resolved = resolve_with_margin(ctx, f, fragment, excluded_family)
    if resolved:
        return resolved
    if not ctx.stage["token"]:
        return None
    resolved = resolve_token_role(ctx, f, fragment, excluded_family)
    if resolved:
        record_event(ctx, "V12 TOKEN RECOVERY", filter=f, fragment=fragment, resolution=resolved)
    return resolved
