"""Value aliases."""

from __future__ import annotations

from collections import defaultdict

from dedup_engine.canonical.group_membership import value_set
from dedup_engine.config.matching import (
    JINA_MARGIN,
    JINA_THRESHOLD,
    V8_ALIAS_MIN_SUPPORT,
    V9_ALIAS_MARGIN,
    V9_ALIAS_MIN_SUPPORT,
    V9_ALIAS_THRESHOLD,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event
from dedup_engine.extraction.segmentation import contains_tokens, normalized_tokens
from dedup_engine.extraction.title_recovery import rank_title
from dedup_engine.learning.value_similarity import is_text_value


def wrap_alias_check(ctx: JobContext, original_check, base, aliases):
    families = base.product_families
    raw = base.raw_values
    family_members = defaultdict(set)
    for pid, entries in families.items():
        for family in entries:
            family_members[family].add(pid)

    def canonical(f, value):
        return aliases.get((f, value), value)

    def original(pid, f):
        return {canonical(f, value) for value in raw.get(pid, {}).get(f, set())}

    def title_has(pid, value):
        return contains_tokens(
            normalized_tokens(ctx.products[pid].get("title") or ""), normalized_tokens(value)
        )

    def check(a, b):
        matches, conflicts, unresolved, checked = original_check(a, b)
        if conflicts or not unresolved:
            return (matches, conflicts, unresolved, checked)
        shared = families.get(a, set()) & families.get(b, set())
        if not shared or not matches:
            return (matches, conflicts, unresolved, checked)
        peers = set()
        for family in shared:
            peers.update(family_members[family])
        remaining = []
        accepted = []
        for item in unresolved:
            f, va, vb, reason = item
            if reason != "uncertain_semantic_equivalence":
                remaining.append(item)
                continue
            xa = value_set(va)
            xb = value_set(vb)
            if len(xa) != 1 or len(xb) != 1:
                remaining.append(item)
                continue
            x = canonical(f, next(iter(xa)))
            y = canonical(f, next(iter(xb)))
            if not (is_text_value(x) and is_text_value(y)):
                remaining.append(item)
                continue
            short_value, long_value = sorted((x, y), key=lambda value: len(normalized_tokens(value)))
            short_tokens = normalized_tokens(short_value)
            long_tokens = normalized_tokens(long_value)
            if len(long_tokens) <= len(short_tokens) or not contains_tokens(long_tokens, short_tokens):
                remaining.append(item)
                continue
            local_values = set()
            for pid in peers:
                local_values.update(original(pid, f))
            local_values = sorted(
                {value for value in local_values if is_text_value(value) and value != long_value}
                | {short_value}
            )
            ranked = rank_title(ctx, f, [long_value], local_values)
            selected_score = next((score for score, value, fragment in ranked if value == short_value))
            alternatives = [score for score, value, fragment in ranked if value != short_value]
            gap = selected_score - max(alternatives) if alternatives else None
            long_stores = {ctx.stores[pid] for pid in peers if long_value in original(pid, f)}
            short_stores = {ctx.stores[pid] for pid in peers if short_value in original(pid, f)}
            independent_support = {
                pid
                for pid in peers - {a, b}
                if original(pid, f) == {short_value} and title_has(pid, long_value)
            }
            evidence_a = original(a, f) == {x} or (not original(a, f) and title_has(a, x))
            evidence_b = original(b, f) == {y} or (not original(b, f) and title_has(b, y))
            rejection = None
            if not evidence_a or not evidence_b:
                rejection = "missing_original_or_title_evidence"
            elif long_stores & short_stores:
                rejection = "same_store_value_contrast"
            elif selected_score < JINA_THRESHOLD:
                rejection = "below_threshold"
            elif gap is None or gap < JINA_MARGIN:
                rejection = "insufficient_margin"
            elif len(independent_support) < V8_ALIAS_MIN_SUPPORT and (
                not confirm_alias_fallback(
                    ctx,
                    a,
                    b,
                    f,
                    short_value=short_value,
                    long_value=long_value,
                    score=selected_score,
                    gap=gap,
                    original=original,
                    title_has=title_has,
                    peers=peers,
                    x=x,
                    y=y,
                    unresolved=unresolved,
                )
            ):
                rejection = "insufficient_independent_support"
            record_event(
                ctx,
                "ALIAS DECISION",
                pair=(a, b),
                filter=f,
                short=short_value,
                long=long_value,
                cosine=selected_score,
                margin=gap,
                candidates=ranked,
                support=sorted(independent_support),
                rejection=rejection,
            )
            if rejection:
                remaining.append(item)
            else:
                accepted.append((f, short_value, long_value))
                record_event(
                    ctx,
                    "ACCEPTED LOCAL ALIAS",
                    pair=(a, b),
                    filter=f,
                    short=short_value,
                    long=long_value,
                )
        final_remaining = []
        for item in remaining:
            target_f, va, vb, reason = item
            if reason != "missing_variant_evidence" or bool(va) == bool(vb) or (not accepted):
                final_remaining.append(item)
                continue
            missing = a if not va else b
            known = b if not va else a
            expected = {canonical(target_f, value) for value in value_set(vb if not va else va)}
            if (
                len(expected) != 1
                or original(missing, target_f)
                or original(known, target_f) != expected
            ):
                final_remaining.append(item)
                continue
            completed = False
            for f, short_value, long_value in accepted:
                if (f, target_f) not in ctx.hierarchy_audit["hierarchy_patterns"]:
                    continue
                mapping = defaultdict(set)
                for pid in peers - {a, b}:
                    if original(pid, f) not in ({short_value}, {long_value}):
                        continue
                    target = original(pid, target_f)
                    if len(target) != 1:
                        continue
                    mapping[next(iter(target))].add(pid)
                if set(mapping) != expected:
                    continue
                value = next(iter(expected))
                if len(mapping[value]) < V8_ALIAS_MIN_SUPPORT:
                    continue
                completed = True
                record_event(
                    ctx,
                    "ALIAS HIERARCHY COMPLETION",
                    pair=(a, b),
                    source_filter=f,
                    target_filter=target_f,
                    value=value,
                    support=sorted(mapping[value]),
                )
                break
            if not completed:
                final_remaining.append(item)
        return (matches, conflicts, final_remaining, checked)

    return check


def other_alias_evidence(ctx: JobContext, a, b, source_f, original):
    attrs = ctx.evidence["attributes"]
    common = attrs.get(a, set()) & attrs.get(b, set())
    matches = []
    for f in sorted(common):
        if f == source_f:
            continue
        va = original(a, f)
        vb = original(b, f)
        if not va or not vb:
            continue
        if va == vb:
            matches.append((f, sorted(va)))
    accepted = len(matches) >= 2
    record_event(
        ctx,
        "V10 ALIAS ORIGINAL EVIDENCE",
        pair=(a, b),
        excluded_filter=source_f,
        matches=matches,
        count=len(matches),
        accepted=accepted,
    )
    return accepted


def confirm_alias_fallback(
    ctx: JobContext,
    a,
    b,
    f,
    *,
    short_value,
    long_value,
    score,
    gap,
    original,
    title_has,
    peers,
    x,
    y,
    unresolved,
):
    peers = set(peers) - {a, b}
    event = {
        "pair": (a, b),
        "filter": f,
        "short": short_value,
        "long": long_value,
        "score": score,
        "gap": gap,
    }

    def reject(reason, **details):
        record_event(ctx, "V9 ALIAS FALLBACK", **event, accepted=False, reason=reason, **details)
        return False

    if score < V9_ALIAS_THRESHOLD:
        return reject("below_strong_similarity")
    if gap is None or gap < V9_ALIAS_MARGIN:
        return reject("below_strong_margin")
    signatures = ctx.evidence.get("model_signatures", {})
    sa = signatures.get(a)
    sb = signatures.get(b)
    if (
        not sa
        or not sb
        or (not sa["known"])
        or (not sb["known"])
        or (sa["filter"] != sb["filter"])
        or (sa["anchor"] != sb["anchor"])
    ):
        return reject("model_identity_not_confirmed")
    if not other_alias_evidence(ctx, a, b, f, original):
        return reject("insufficient_other_matches")
    if x == long_value and y == short_value:
        long_pid, short_pid = (a, b)
    elif y == long_value and x == short_value:
        long_pid, short_pid = (b, a)
    else:
        return reject("unexpected_value_direction")
    if (
        not title_has(long_pid, long_value)
        or not title_has(short_pid, short_value)
        or original(short_pid, f) != {short_value}
    ):
        return reject("missing_exact_title_or_original_evidence")
    long_original = original(long_pid, f)
    if long_original and long_original != {long_value}:
        return reject("conflicting_original_long_value")
    short_tokens = normalized_tokens(short_value)
    long_tokens = normalized_tokens(long_value)
    alternatives = set()
    for pid in peers:
        for value in original(pid, f):
            if value in {short_value, long_value}:
                continue
            if not is_text_value(value):
                continue
            candidate_tokens = normalized_tokens(value)
            if contains_tokens(candidate_tokens, short_tokens) or contains_tokens(
                long_tokens, candidate_tokens
            ):
                alternatives.add(value)
    if alternatives:
        return reject("competing_local_expansion", alternatives=sorted(alternatives))
    short_support = {
        pid
        for pid in peers
        if original(pid, f) == {short_value}
        and title_has(pid, short_value)
        and (ctx.stores[pid] == ctx.stores[short_pid])
    }
    if len(short_support) < V9_ALIAS_MIN_SUPPORT:
        return reject("insufficient_local_short_support", support=sorted(short_support))
    hierarchy_proposals = []
    for item in unresolved:
        target_f, va, vb, reason = item
        if reason != "missing_variant_evidence":
            continue
        if bool(va) == bool(vb):
            continue
        missing = a if not va else b
        known = b if not va else a
        if missing != long_pid or known != short_pid:
            continue
        if (f, target_f) not in ctx.hierarchy_audit["hierarchy_patterns"]:
            continue
        expected = original(short_pid, target_f)
        if len(expected) != 1:
            continue
        if original(long_pid, target_f):
            continue
        expected_value = next(iter(expected))
        mapping = defaultdict(set)
        for pid in short_support:
            values = original(pid, target_f)
            if len(values) != 1:
                continue
            value = next(iter(values))
            mapping[value].add(pid)
        if set(mapping) != expected:
            continue
        supporting_pids = mapping[expected_value]
        if len(supporting_pids) < V9_ALIAS_MIN_SUPPORT:
            continue
        hierarchy_proposals.append(
            {
                "target_filter": target_f,
                "target_value": expected_value,
                "support": sorted(supporting_pids),
            }
        )
    if not hierarchy_proposals:
        return reject("no_independent_hierarchy_support", short_support=sorted(short_support))
    record_event(
        ctx,
        "V9 ALIAS FALLBACK",
        **event,
        accepted=True,
        reason="strong_local_context",
        model=sa["anchor"],
        short_support=sorted(short_support),
        hierarchy=hierarchy_proposals,
    )
    return True
