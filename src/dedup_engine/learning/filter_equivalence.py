"""Filter equivalence."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from dedup_engine.config.matching import (
    JINA_MARGIN,
    JINA_THRESHOLD,
    V10_FILTER_MIN_AGREEMENT,
    V10_FILTER_MIN_FAMILIES,
    V10_FILTER_MIN_PAIRS,
    V10_FILTER_MIN_VALUES,
    V10_FILTER_NAME_THRESHOLD,
    V11_FILTER_THRESHOLD,
    V11_MIN_AGREEMENT,
    V11_MIN_FAMILIES,
    V11_MIN_PAIRS,
    V11_SEMANTIC_NAME_THRESHOLD,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event, trace
from dedup_engine.extraction.title_recovery import rank_title
from dedup_engine.learning.compound_patterns import numeric_equivalent
from dedup_engine.learning.value_similarity import (
    ensure_context_embeddings,
    is_text_value,
)
from dedup_engine.normalization.frequency import equal_numeric


def learn_filter_plan(ctx: JobContext):
    profiles = defaultdict(set)
    product_values = defaultdict(lambda: defaultdict(set))
    filter_stores = defaultdict(set)
    for record in ctx.records:
        if record["boolean"]:
            continue
        value = record.get("value")
        if not value:
            continue
        pid = record["pid"]
        f = record["filter"]
        profiles[f].add(value)
        product_values[f][pid].add(value)
        filter_stores[f].add(ctx.stores[pid])
    # Previously separated filters must not
    # be reunited by the new filter learner.
    forbidden = set()
    for old_f, partitions in ctx.filter_partitions.items():
        for left, right in combinations(partitions, 2):
            for x in left:
                for y in right:
                    forbidden.add(frozenset(((old_f[0], x), (old_f[0], y))))
    signatures = ctx.evidence.get("model_signatures", {})
    ensure_context_embeddings(ctx, {f[1] for f in profiles})
    candidates = []
    for fa, fb in combinations(sorted(profiles), 2):
        if fa[0] != fb[0]:
            continue
        if filter_stores[fa] & (filter_stores[fb]):
            continue
        if any(
            frozenset(((fa[0], x), (fb[0], y))) in forbidden
            for x in ctx.name_members[fa]
            for y in ctx.name_members[fb]
        ):
            continue
        name_score = float(np.dot(ctx.context_embeddings[fa[1]], ctx.context_embeddings[fb[1]]))
        if name_score < V10_FILTER_NAME_THRESHOLD:
            continue
        matching = []
        different = []
        observed_families = set()
        distinct_values = set()
        multivalue = 0
        for a, b in ctx.seed_pairs:
            for x, y in ((a, b), (b, a)):
                va = product_values[fa].get(x, set())
                vb = product_values[fb].get(y, set())
                if not va or not vb:
                    continue
                if len(va) != 1 or len(vb) != 1:
                    multivalue += 1
                    continue
                value_a = next(iter(va))
                value_b = next(iter(vb))
                signature = signatures.get(y)
                if not signature:
                    continue
                if not signature["known"]:
                    continue
                equal = value_a == value_b or numeric_equivalent(ctx, fa, value_a, value_b)
                if equal:
                    matching.append((x, y, value_a, value_b))
                    observed_families.add(signature["anchor"])
                    distinct_values.add(value_a)
                else:
                    different.append((x, y, value_a, value_b))
        total = len(matching) + len(different)
        if total < V10_FILTER_MIN_PAIRS:
            continue
        agreement = len(matching) / total
        approved = (
            multivalue == 0
            and agreement >= V10_FILTER_MIN_AGREEMENT
            and len(observed_families) >= V10_FILTER_MIN_FAMILIES
            and len(distinct_values) >= V10_FILTER_MIN_VALUES
        )
        event = {
            "filters": (fa, fb),
            "name_cosine": name_score,
            "matching": matching,
            "different": different,
            "agreement": agreement,
            "compared_pairs": total,
            "distinct_values": sorted(distinct_values),
            "families": sorted(observed_families),
            "multivalue": multivalue,
            "approved": approved,
        }
        record_event(ctx, "V10 FILTER VALIDATION", **event)
        if approved:
            candidates.append(event)
    # Reject ambiguous many-to-one mappings.
    connections = Counter(f for candidate in candidates for f in candidate["filters"])
    for candidate in candidates:
        fa, fb = candidate["filters"]
        if connections[fa] != 1 or connections[fb] != 1:
            record_event(
                ctx,
                "V10 FILTER MERGE REJECTED",
                filters=(fa, fb),
                reason="multiple_equivalence_candidates",
            )
            continue
        # Keep the more widely populated
        # canonical filter as representative.
        target, source = sorted((fa, fb), key=lambda f: (-len(product_values[f]), f))
        ctx.learned_plan.append((target, source))
        record_event(
            ctx,
            "V10 FILTER MERGE PLAN",
            target=target,
            source=source,
            agreement=candidate["agreement"],
            compared_pairs=candidate["compared_pairs"],
        )
    trace("Learned filter merge plan:", ctx.learned_plan)


def semantic_value_match(ctx: JobContext, f, x, y, values_a, values_b, cache):
    if not (is_text_value(x) and is_text_value(y)):
        return False
    # Preserve distinct values already observed
    # together in the same original filter.
    if x != y and ({x, y} <= values_a or {x, y} <= values_b):
        return False
    key = (f, x, y)
    if key in cache:
        return cache[key]
    forward_values = sorted(value for value in values_b if is_text_value(value))
    backward_values = sorted(value for value in values_a if is_text_value(value))
    if len(forward_values) < 2 or len(backward_values) < 2:
        cache[key] = False
        return False
    forward = rank_title(ctx, f, [x], forward_values)
    backward = rank_title(ctx, f, [y], backward_values)
    if len(forward) < 2 or len(backward) < 2:
        cache[key] = False
        return False
    score_a, best_a, _ = forward[0]
    score_b, best_b, _ = backward[0]
    gap_a = score_a - forward[1][0]
    gap_b = score_b - backward[1][0]
    accepted = (
        best_a == y
        and best_b == x
        and min(score_a, score_b) >= JINA_THRESHOLD
        and min(gap_a, gap_b) >= JINA_MARGIN
    )
    record_event(
        ctx,
        "V11 FILTER VALUE SEMANTIC",
        filter=f,
        value_a=x,
        value_b=y,
        forward=forward[:3],
        backward=backward[:3],
        accepted=accepted,
    )
    cache[key] = accepted
    return accepted


def compare_value_sets(ctx: JobContext, fa, va, vb, profile_a, profile_b, semantic, cache):
    if va == vb:
        return "exact"
    if len(va) != len(vb):
        # Report a possible subset relationship.
        # Do not treat it as exact equivalence.
        smaller, larger = sorted((va, vb), key=len)
        if all(any(equal_numeric(ctx, fa, x, y) for y in larger) for x in smaller):
            return "subset"
        return "multivalue_conflict"
    # Require unambiguous one-to-one correspondence.
    edges = defaultdict(set)
    for x in va:
        for y in vb:
            equal = equal_numeric(ctx, fa, x, y)
            if not equal and semantic:
                equal = semantic_value_match(ctx, fa, x, y, profile_a, profile_b, cache)
            if equal:
                edges[x].add(y)
    if all(len(edges[x]) == 1 for x in va):
        assigned = {next(iter(edges[x])) for x in va}
        if assigned == vb:
            return "equivalent"
    return "different"


def refine_filter_plan(ctx: JobContext):
    profiles = defaultdict(set)
    product_values = defaultdict(lambda: defaultdict(set))
    filter_stores = defaultdict(set)
    for record in ctx.records:
        if record["boolean"]:
            continue
        f = record["filter"]
        value = record["value"]
        pid = record["pid"]
        if not value:
            continue
        profiles[f].add(value)
        product_values[f][pid].add(value)
        filter_stores[f].add(ctx.stores[pid])
    # Reuse the original V7 separation constraints.
    forbidden = set()
    for old_f, partitions in ctx.filter_partitions.items():
        for left, right in combinations(partitions, 2):
            for x in left:
                for y in right:
                    forbidden.add(frozenset(((old_f[0], x), (old_f[0], y))))
    ensure_context_embeddings(ctx, {f[1] for f in profiles})
    signatures = ctx.evidence.get("model_signatures", {})
    strict_candidates = []
    extended_candidates = []
    cache = {}
    for fa, fb in combinations(sorted(profiles), 2):
        if fa[0] != fb[0]:
            continue
        if filter_stores[fa] & filter_stores[fb]:
            continue
        if any(
            frozenset(((fa[0], x), (fb[0], y))) in forbidden
            for x in ctx.name_members[fa]
            for y in ctx.name_members[fb]
        ):
            continue
        name_score = float(np.dot(ctx.context_embeddings[fa[1]], ctx.context_embeddings[fb[1]]))
        if name_score < V11_FILTER_THRESHOLD:
            continue
        observations = []
        for a, b in ctx.seed_pairs:
            for x, y in ((a, b), (b, a)):
                va = product_values[fa].get(x, set())
                vb = product_values[fb].get(y, set())
                if not va or not vb:
                    continue
                sa = signatures.get(x)
                sb = signatures.get(y)
                if not sa or not sb:
                    continue
                if not (sa["known"] and sb["known"] and sa["anchor"] == sb["anchor"]):
                    continue
                observations.append((x, y, va, vb, sa["anchor"]))
        if len(observations) < V11_MIN_PAIRS:
            continue
        exact = []
        equivalent = []
        subsets = []
        different = []
        families = set()
        distinct = set()
        for x, y, va, vb, family in observations:
            status = compare_value_sets(
                ctx,
                fa,
                va,
                vb,
                profiles[fa],
                profiles[fb],
                semantic=(name_score >= V11_SEMANTIC_NAME_THRESHOLD),
                cache=cache,
            )
            item = (x, y, sorted(va), sorted(vb))
            if status == "exact":
                exact.append(item)
            elif status == "equivalent":
                equivalent.append(item)
            elif status == "subset":
                subsets.append(item)
            else:
                different.append((*item, status))
            if status in ("exact", "equivalent"):
                families.add(family)
                distinct.update(va)
        matched = len(exact) + len(equivalent)
        total = len(observations)
        agreement = matched / total
        # Require at least three distinct matching
        # values in the standard validation.
        diverse = len(distinct) >= 3
        # Separate experimental path for filters
        # with naturally limited observed values.
        low_cardinality = len(distinct) >= 2 and total >= 10 and name_score >= 0.70 and agreement == 1.0
        basic = (
            len(families) >= V11_MIN_FAMILIES
            and (diverse or low_cardinality)
            and agreement >= V11_MIN_AGREEMENT
        )
        strict = basic and not subsets
        # Allow a small number of subset cases
        # only in a separate experimental run.
        extended = (
            basic
            and not strict
            and name_score >= 0.84
            and matched >= 20
            and len(subsets) / total <= 0.05
            and not different
        )
        target, source = sorted((fa, fb), key=lambda f: (-len(product_values[f]), f))
        event = {
            "filters": (fa, fb),
            "target": target,
            "source": source,
            "name_similarity": name_score,
            "compared_pairs": total,
            "exact": len(exact),
            "equivalent": len(equivalent),
            "subsets": subsets,
            "different": different,
            "agreement": agreement,
            "families": sorted(families),
            "distinct_values": sorted(distinct),
            "strict_approved": strict,
            "extended_approved": extended,
            "low_cardinality_path": (low_cardinality),
            "matched_details": exact + equivalent,
        }
        ctx.equivalence_audit.append(event)
        if strict:
            strict_candidates.append(event)
        if extended:
            extended_candidates.append(event)
    # Keep the existing battery merge as reference.
    ctx.strict_plan[:] = ctx.reference_filter_plan
    used = {f for pair in ctx.strict_plan for f in pair}

    def add_unambiguous(candidates, destination, used):
        remaining = [candidate for candidate in candidates if not (set(candidate["filters"]) & used)]
        connections = Counter(f for candidate in remaining for f in candidate["filters"])
        for item in remaining:
            fa, fb = item["filters"]
            if connections[fa] != 1 or connections[fb] != 1:
                trace("Ambiguous filter mapping:", (fa, fb))
                continue
            pair = (item["target"], item["source"])
            destination.append(pair)
            used.update(pair)

    add_unambiguous(strict_candidates, ctx.strict_plan, used)
    ctx.extended_plan[:] = ctx.strict_plan
    add_unambiguous(extended_candidates, ctx.extended_plan, set(used))
    trace("Strict filter plan:", ctx.strict_plan)
    trace("Extended filter plan:", ctx.extended_plan)
