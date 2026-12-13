"""Apply variant evidence after model review and before ranking."""

from dedup_engine.config.matching import (
    IDF_THRESHOLD,
    MIN_MATCH_RATIO,
    MIN_MATCHED_FILTERS,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event, record_hierarchy_event
from dedup_engine.learning.value_similarity import is_text_value
from dedup_engine.matching.fragment_resolution import resolve_with_roles
from dedup_engine.matching.model_contrast import review_model
from dedup_engine.matching.variant_resolution import resolve_with_hierarchy


def variant_contrast(ctx: JobContext, a, b):
    resolve = resolve_with_hierarchy if ctx.experimental else resolve_with_roles
    data = ctx.evidence.get("v10_variant")
    if not data:
        return None
    signatures = ctx.evidence.get("model_signatures", {})
    sa = signatures.get(a)
    sb = signatures.get(b)
    if not sa or not sb:
        return None
    if not (sa["known"] and sb["known"] and sa["anchor"] == sb["anchor"]):
        return None
    family = sa["anchor"]
    original = data["original"]
    for source, target in ((a, b), (b, a)):
        tail = data["tails"].get(source)
        if not tail:
            continue
        if not tail["numeric_signature"]:
            continue
        sibling_key = (ctx.categories[source], ctx.stores[source], family, tail["numeric_signature"])
        peers = [pid for pid in data["siblings"].get(sibling_key, []) if pid != source]
        if not peers:
            continue
        for f in sorted(data["filters"]):
            if f[0] != ctx.categories[source]:
                continue
            if original(source, f):
                continue
            target_values = original(target, f)
            if len(target_values) != 1:
                continue
            target_value = next(iter(target_values))
            if not is_text_value(target_value):
                continue
            resolved = resolve(ctx, f, tail["fragment"], family)
            if not resolved:
                record_event(
                    ctx,
                    "V10 VARIANT UNCERTAIN",
                    pair=(a, b),
                    filter=f,
                    fragment=tail["fragment"],
                    target_value=target_value,
                )
                continue
            if resolved["value"] == target_value:
                record_event(
                    ctx,
                    "V10 VARIANT SUPPORT",
                    pair=(a, b),
                    filter=f,
                    fragment=tail["fragment"],
                    resolution=resolved,
                )
                continue
            # Require independent catalog evidence
            # that the two values represent contrast.
            contrast_support = {
                anchor
                for (candidate_f, anchor, store), values in data["family_values"].items()
                if candidate_f == f and anchor != family and {target_value, resolved["value"]} <= values
            }
            if not contrast_support:
                continue
            # A sibling with identical numeric title
            # attributes must support the target value.
            sibling_support = []
            for pid in peers:
                peer_tail = data["tails"].get(pid)
                if not peer_tail:
                    continue
                if peer_tail["fragment"] == (tail["fragment"]):
                    continue
                peer_value = resolve(ctx, f, peer_tail["fragment"], family)
                if not peer_value:
                    continue
                if peer_value["value"] != (target_value):
                    continue
                sibling_support.append(
                    {"pid": pid, "fragment": peer_tail["fragment"], "resolution": peer_value}
                )
            if not sibling_support:
                continue
            return {
                "filter": f,
                "source": source,
                "target": target,
                "source_fragment": tail["fragment"],
                "source_resolution": resolved,
                "target_value": target_value,
                "sibling_support": (sibling_support),
                "contrast_families": sorted(contrast_support),
            }
    return None


def review_variant(ctx: JobContext, a, b, result):

    if not isinstance(result, dict):
        return result
    if ctx.variant_mode["variant"] and result.get("status") in ("eligible", "variant_unresolved"):
        contrast = variant_contrast(ctx, a, b)
        if contrast:
            record_event(
                ctx,
                "V10 VARIANT CONTRAST",
                pair=(a, b),
                previous_status=result["status"],
                previous_score=result.get("score"),
                **contrast,
            )
            result = dict(result)
            result["status"] = "variant_contrast_review"
            return result
    return review_model(ctx, a, b, result)


def review_variant_recovery(ctx: JobContext, a, b, result):
    result = review_variant(ctx, a, b, result)
    if not ctx.resolution_flags["recovery"]:
        return result
    if not isinstance(result, dict):
        return result
    if result.get("status") != ("variant_unresolved"):
        return result
    if result.get("hard") or result.get("soft"):
        return result
    if (
        result.get("score", 0) < IDF_THRESHOLD
        or result.get("ratio", 0) < MIN_MATCH_RATIO
        or len(result.get("matched", [])) < MIN_MATCHED_FILTERS
    ):
        return result
    if ctx.stores[a] == ctx.stores[b]:
        return result
    state = ctx.variant_state
    if state is None:
        return result
    sa = state["signatures"].get(a, {})
    sb = state["signatures"].get(b, {})
    if not (sa.get("known") and sb.get("known") and sa["anchor"] == sb["anchor"]):
        return result
    family = sa["anchor"]
    tails = state["original"].get("tails", {})
    ta = tails.get(a, {})
    tb = tails.get(b, {})
    numeric_a = ta.get("numeric_signature")
    numeric_b = tb.get("numeric_signature")
    # Conservative positive recovery requires
    # confirmed equivalent numeric configurations.
    if not (numeric_a and numeric_b and numeric_a == numeric_b):
        return result
    unresolved = result.get("variant_unknown", [])
    if not unresolved:
        return result
    recovered = []
    detailed_confirmed = False
    new_evidence = False
    detail_filters = {detail for detail, _ in state["relations"]}
    for item in unresolved:
        if len(item) != 4:
            return result
        f, left, right, reason = item
        if reason != ("missing_variant_evidence"):
            return result
        if not left and len(right) == 1:
            source = a
            target = b
            expected = right[0]
        elif not right and len(left) == 1:
            source = b
            target = a
            expected = left[0]
        else:
            return result
        source_values = state["raw"].get(source, {}).get(f, set())
        target_values = state["raw"].get(target, {}).get(f, set())
        if source_values or target_values != {expected}:
            return result
        fragment = tails.get(source, {}).get("fragment", "")
        if not fragment:
            return result
        proposal = resolve_with_hierarchy(ctx, f, fragment, family)
        if not proposal or proposal["value"] != expected:
            return result
        method = proposal.get("method", "")
        original_method = proposal.get("original_method", method)
        if f in detail_filters:
            # Never confirm an exact variant using
            # only a coarse token or parent value.
            if original_method not in {"exact", "contextual", "cross_family"}:
                return result
            detailed_confirmed = True
        if method.startswith("v14_"):
            new_evidence = True
        recovered.append(
            {
                "filter": f,
                "source": source,
                "target": target,
                "fragment": fragment,
                "resolution": proposal,
            }
        )
    if not (detailed_confirmed and new_evidence):
        return result
    updated = dict(result)
    updated["status"] = "eligible"
    updated["variant_unknown"] = []
    # Preserve the existing IDF score.
    # No artificial bonus for recovered values.
    # Normal mutual-best ranking still applies.
    record_hierarchy_event(
        ctx,
        "VARIANT_RECOVERY",
        pair=(a, b),
        previous_status=(result["status"]),
        new_status="eligible",
        score=result["score"],
        recovered=recovered,
    )
    return updated
