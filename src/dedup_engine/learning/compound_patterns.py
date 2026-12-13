"""Compound patterns."""

from __future__ import annotations

from collections import defaultdict

from dedup_engine.config.matching import (
    V3_COMPOUND_MIN_FAMILIES,
    V3_COMPOUND_MIN_SHAPES,
    V3_CONTEXT_MIN_MATCHES,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.normalization.ordered_compound import parse_ordered_compound


def units_compatible(ctx: JobContext, f, arity, ua, ub):
    if ua == ub:
        return True
    if ua and ub:
        return False
    explicit_unit = ua or ub
    return ctx.compound_units.get((f, arity)) == {explicit_unit}


def learn_compound_patterns(ctx: JobContext, raw_values, product_families, aliases):
    units = defaultdict(set)
    ctx.compound_orientation = defaultdict(set)
    ctx.compound_rules = set()
    compounds = defaultdict(dict)
    for pid, filters in raw_values.items():
        for f, values in filters.items():
            if len(values) != 1:
                continue
            value = next(iter(values))
            parsed = parse_ordered_compound(value)
            if parsed is None:
                continue
            shape, unit = parsed
            compounds[pid][f] = parsed
            if unit:
                units[f, len(shape)].add(unit)
            sorted_shape = tuple(sorted(shape))
            ctx.compound_orientation[(f, ctx.stores[pid], sorted_shape)].add(shape)
    ctx.compound_units = dict(units)
    evidence = defaultdict(lambda: {"shapes": set(), "families": set()})
    for a, b in ctx.simple_candidate_pairs:
        shared_families = product_families[a] & product_families[b]
        if not shared_families:
            continue
        ca = raw_values[a]
        cb = raw_values[b]
        common = ca.keys() & cb.keys()
        matching_context = set()
        for f in common:
            if len(ca[f]) != 1 or len(cb[f]) != 1:
                continue
            x = next(iter(ca[f]))
            y = next(iter(cb[f]))
            if aliases.get((f, x), x) == (aliases.get((f, y), y)):
                matching_context.add(f)
        for f in compounds[a].keys() & compounds[b].keys():
            if len(matching_context - {f}) < V3_CONTEXT_MIN_MATCHES:
                continue
            sa, ua = compounds[a][f]
            sb, ub = compounds[b][f]
            if sa == sb:
                continue
            if len(sa) != 2 or sa != tuple(reversed(sb)):
                continue
            if not units_compatible(ctx, f, len(sa), ua, ub):
                continue
            sorted_shape = tuple(sorted(sa))
            store_pair = tuple(sorted((ctx.stores[a], ctx.stores[b])))
            # Reject observed orientation differences
            # within the same store.
            if any(len(ctx.compound_orientation[(f, store, sorted_shape)]) > 1 for store in store_pair):
                continue
            pattern = (f, store_pair, len(sa))
            evidence[pattern]["shapes"].add(sorted_shape)
            evidence[pattern]["families"].update(shared_families)
    for pattern, support in evidence.items():
        if (
            len(support["shapes"]) >= V3_COMPOUND_MIN_SHAPES
            and len(support["families"]) >= V3_COMPOUND_MIN_FAMILIES
        ):
            ctx.compound_rules.add(pattern)
            ctx.compound_audit["compound_patterns"][pattern] = (
                len(support["shapes"]),
                len(support["families"]),
            )


def compound_equal(ctx: JobContext, f, x, y, a, b):
    pa = parse_ordered_compound(x)
    pb = parse_ordered_compound(y)
    if pa is None or pb is None:
        return False
    sa, ua = pa
    sb, ub = pb
    if not units_compatible(ctx, f, len(sa), ua, ub):
        return False
    # Identical ordered numbers.
    if sa == sb:
        return True
    # Reversed numbers require a learned pattern.
    if len(sa) != 2 or sa != tuple(reversed(sb)):
        return False
    store_pair = tuple(sorted((ctx.stores[a], ctx.stores[b])))
    if (f, store_pair, len(sa)) not in ctx.compound_rules:
        return False
    sorted_shape = tuple(sorted(sa))
    if any(len(ctx.compound_orientation[(f, store, sorted_shape)]) > 1 for store in store_pair):
        return False
    return True


def numeric_equivalent(ctx: JobContext, f, a, b):
    if a == b:
        return True
    pa = parse_ordered_compound(a)
    pb = parse_ordered_compound(b)
    if pa is None or pb is None:
        return False
    da, ua = pa
    db, ub = pb
    if len(da) != len(db):
        return False
    if ua and ub and ua != ub:
        return False
    if len(da) > 2 and not units_compatible(ctx, f, len(da), ua, ub):
        return False
    if tuple(da) == tuple(db):
        return True
    # Reversed dimensions are considered only
    # for filters with a learned orientation pattern.
    # This remains a filter audit, not a merge rule.
    learned_orientation = len(da) == 2 and any(
        isinstance(key, tuple) and len(key) == 3 and key[0] == f and key[2] == len(da)
        for key in ctx.compound_audit.get("compound_patterns", {})
    )
    return learned_orientation and tuple(da) == tuple(reversed(db))
