"""Variant hierarchy."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from dedup_engine.config.matching import (
    JINA_THRESHOLD,
    V3_HIERARCHY_SUPPORT,
    V5_HIERARCHY_MIN_FAMILIES,
    V5_HIERARCHY_MIN_PURITY,
    V5_HIERARCHY_MIN_VALUES,
    V7_HIERARCHY_MIN_SUPPORT,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import (
    bridge_diagnostics,
    hierarchy_rejection,
    job_diagnostics,
)
from dedup_engine.extraction.lexical_recovery import contains_phrase
from dedup_engine.learning.compound_patterns import learn_compound_patterns
from dedup_engine.learning.hierarchy_evidence import local_hierarchy
from dedup_engine.learning.value_similarity import is_text_value
from dedup_engine.matching.semantic_values import cosine
from dedup_engine.matching.variant_correlation import build_correlation_check
from dedup_engine.normalization.specification_values import value_type


def canonical_evidence(base, aliases):
    def canonical(f, value):
        return aliases.get((f, value), value)

    def evidence(pid, f):
        return {canonical(f, value) for value in base.get_evidence(pid, f)}

    return canonical, evidence


def related_filters(ctx: JobContext, variants, excluded=()):
    learned_filters = {f for filters in variants.values() for f in filters if f not in excluded}
    related = defaultdict(set)
    for f, g in combinations(sorted(learned_filters), 2):
        if f[0] != g[0]:
            continue
        score = max(
            cosine(ctx, x, y)
            for x in ctx.name_members.get(f, {f[1]})
            for y in ctx.name_members.get(g, {g[1]})
        )
        if score >= JINA_THRESHOLD:
            related[f].add(g)
            related[g].add(f)
    return learned_filters, related


def build_compound_check(ctx: JobContext, records, multi_filters, aliases):
    v2_check, base = build_correlation_check(ctx, records, multi_filters, aliases)
    raw_values = base.raw_values
    product_families = base.product_families
    family_variants = base.family_variants
    learn_compound_patterns(ctx, raw_values, product_families, aliases)

    canonical, evidence = canonical_evidence(base, aliases)
    _, related = related_filters(ctx, family_variants)
    observations = defaultdict(lambda: defaultdict(set))
    family_observations = defaultdict(lambda: defaultdict(set))
    # Learn from original specifications only.
    for pid, filters in raw_values.items():
        confirmed = {}
        for f, values in filters.items():
            if len(values) != 1:
                continue
            value = next(iter(values))
            # Numeric attributes must not be
            # substituted through hierarchy.
            if value_type(value) != "text":
                continue
            value = canonical(f, value)
            if evidence(pid, f) != {value}:
                continue
            confirmed[f] = value
        for f, x in confirmed.items():
            for g in related[f]:
                if g not in confirmed:
                    continue
                y = confirmed[g]
                observations[(f, g, x)][y].add(pid)
                for family in product_families[pid]:
                    family_observations[(family, f, g, x)][y].add(pid)

    def independent_mapping(mapping, excluded):
        return {value: pids - excluded for value, pids in mapping.items() if pids - excluded}

    def predict_relation(families, f, g, x, excluded):
        mapping = independent_mapping(observations.get((f, g, x), {}), excluded)
        if len(mapping) != 1:
            return None
        y, supporting = next(iter(mapping.items()))
        if len(supporting) < V3_HIERARCHY_SUPPORT:
            return None
        reverse = independent_mapping(observations.get((g, f, y), {}), excluded)
        # General-to-specific inference is unsafe
        # when several detailed values exist.
        local_support = set()
        for family in families:
            local = independent_mapping(family_observations.get((family, f, g, x), {}), excluded)
            if local and set(local) != {y}:
                return None
            local_support.update(local.get(y, set()))
        reverse_supported = {value for value, ids in reverse.items() if len(ids) >= V3_HIERARCHY_SUPPORT}
        # Specific-to-general hierarchy supported
        # by several distinct specific values.
        if len(reverse_supported) >= 2:
            return (y, "specific_to_general", len(supporting))
        # Otherwise require independent evidence
        # of a unique relation in this family.
        if len(local_support) >= V3_HIERARCHY_SUPPORT:
            return (y, "family_conditioned", len(local_support))
        return None

    def check(a, b):
        matches, conflicts, unresolved, checked = v2_check(a, b)
        if conflicts:
            return matches, conflicts, unresolved, checked
        families = product_families[a] & product_families[b]
        if not families:
            return matches, conflicts, unresolved, checked
        remaining = []
        for item in unresolved:
            target_f, va, vb, reason = item
            if reason != "missing_variant_evidence":
                remaining.append(item)
                continue
            if bool(va) == bool(vb):
                remaining.append(item)
                continue
            missing = a if not va else b
            known = b if not va else a
            if raw_values[missing].get(target_f):
                remaining.append(item)
                continue
            expected = {canonical(target_f, value) for value in (vb if not va else va)}
            if len(expected) != 1:
                remaining.append(item)
                continue
            y = next(iter(expected))
            predictions = []
            for source_f in related[target_f]:
                source_values = evidence(missing, source_f)
                if len(source_values) != 1:
                    continue
                x = next(iter(source_values))
                other = evidence(known, source_f)
                if other and other != {x}:
                    continue
                prediction = predict_relation(families, source_f, target_f, x, {a, b})
                if prediction:
                    predictions.append((source_f, x, *prediction))
            if not predictions:
                remaining.append(item)
                continue
            # All available predictions must agree.
            if {p[2] for p in predictions} != {y}:
                remaining.append(item)
                continue
            for source_f, x, value, kind, support in predictions:
                ctx.compound_audit["hierarchy_waivers"].add(
                    (min(a, b), max(a, b), source_f, target_f, x, value, kind, support)
                )
        return (matches, conflicts, remaining, checked)

    return check, base


def build_hierarchy_check(ctx: JobContext, records, multi_filters, aliases):
    v4_check, base = build_compound_check(ctx, records, multi_filters, aliases)
    raw_values = base.raw_values
    product_families = base.product_families
    family_variants = base.family_variants

    canonical, evidence = canonical_evidence(base, aliases)
    learned_filters, related = related_filters(ctx, family_variants, multi_filters)
    observations = defaultdict(list)
    for pid, filters in raw_values.items():
        confirmed = {}
        for f, values in filters.items():
            if f not in learned_filters:
                continue
            if len(values) != 1:
                continue
            value = next(iter(values))
            if not is_text_value(value):
                continue
            value = canonical(f, value)
            if evidence(pid, f) == {value}:
                confirmed[f] = value
        for source_f, x in confirmed.items():
            for target_f in related[source_f]:
                if target_f not in confirmed:
                    continue
                observations[source_f, target_f].append((pid, x, confirmed[target_f]))

    def validate_hierarchy(rows, excluded):
        forward = defaultdict(set)
        reverse = defaultdict(set)
        families = set()
        for pid, x, y in rows:
            if pid in excluded:
                continue
            forward[x].add(y)
            reverse[y].add(x)
            families.update(product_families[pid])
        if len(forward) < V5_HIERARCHY_MIN_VALUES:
            return None
        if len(families) < V5_HIERARCHY_MIN_FAMILIES:
            return None
        if len(forward) <= len(reverse):
            return None
        pure = sum((len(values) == 1 for values in forward.values()))
        purity = pure / len(forward)
        if purity < V5_HIERARCHY_MIN_PURITY:
            return None
        fanout = sum((len(values) >= 2 for values in reverse.values()))
        if fanout < 2:
            return None
        return {
            "forward": forward,
            "purity": purity,
            "families": len(families),
            "details": len(forward),
            "general_values": len(reverse),
        }

    patterns = {}
    for relation, rows in observations.items():
        info = validate_hierarchy(rows, set())
        if info:
            patterns[relation] = rows
            ctx.hierarchy_audit["hierarchy_patterns"][relation] = (
                info["details"],
                info["general_values"],
                info["families"],
                info["purity"],
            )

    def check(a, b):
        matches, conflicts, unresolved, checked = v4_check(a, b)
        if conflicts or not unresolved:
            return (matches, conflicts, unresolved, checked)
        shared_families = product_families[a] & product_families[b]
        if not shared_families:
            return (matches, conflicts, unresolved, checked)
        matched_filters = {f for f, values, points in matches}
        remaining = []
        for item in unresolved:
            target_f, va, vb, reason = item
            if reason != "missing_variant_evidence":
                remaining.append(item)
                hierarchy_rejection(ctx, a, b, item, None, "reason != 'missing_variant_evidence'")
                continue
            if bool(va) == bool(vb):
                remaining.append(item)
                hierarchy_rejection(ctx, a, b, item, None, "bool(va) == bool(vb)")
                continue
            missing = a if not va else b
            known = b if not va else a
            if raw_values[missing].get(target_f):
                remaining.append(item)
                hierarchy_rejection(ctx, a, b, item, None, "raw_values[missing].get(target_f)")
                continue
            expected = {canonical(target_f, value) for value in (vb if not va else va)}
            if len(expected) != 1:
                remaining.append(item)
                hierarchy_rejection(ctx, a, b, item, None, "len(expected) != 1")
                continue
            y = next(iter(expected))
            original_general = {
                canonical(target_f, value) for value in raw_values[known].get(target_f, set())
            }
            if original_general != {y}:
                remaining.append(item)
                hierarchy_rejection(ctx, a, b, item, None, "original_general != {y}")
                continue
            proposals = []
            for source_f in matched_filters:
                relation = (source_f, target_f)
                if relation not in patterns:
                    hierarchy_rejection(ctx, a, b, item, source_f, "relation not in patterns")
                    continue
                ea = evidence(a, source_f)
                eb = evidence(b, source_f)
                if len(ea) != 1 or ea != eb:
                    hierarchy_rejection(ctx, a, b, item, source_f, "len(ea) != 1 or ea != eb")
                    continue
                x = next(iter(ea))
                original_detail = {
                    canonical(source_f, value) for value in raw_values[known].get(source_f, set())
                }
                if original_detail != {x}:
                    hierarchy_rejection(ctx, a, b, item, source_f, "original_detail != {x}")
                    continue
                independent = validate_hierarchy(patterns[relation], {a, b})
                if independent is None:
                    hierarchy_rejection(ctx, a, b, item, source_f, "independent is None")
                    continue
                observed = independent["forward"].get(x, set())
                observed, v6_blocked = local_hierarchy(
                    ctx,
                    patterns[relation],
                    product_families,
                    shared_families,
                    a,
                    b,
                    x,
                    y,
                    observed,
                    source_f,
                    target_f,
                )
                if v6_blocked:
                    hierarchy_rejection(ctx, a, b, item, source_f, "local_family_conflict")
                    continue
                missing_detail = {
                    canonical(source_f, value) for value in raw_values[missing].get(source_f, set())
                }
                if missing_detail:
                    if missing_detail != {x}:
                        hierarchy_rejection(ctx, a, b, item, source_f, "missing_detail != {x}")
                        continue
                elif not contains_phrase(ctx, missing, x):
                    hierarchy_rejection(ctx, a, b, item, source_f, "not v5_contains_phrase(missing, x)")
                    continue
                if not observed:
                    if not (contains_phrase(ctx, a, x) and contains_phrase(ctx, b, x)):
                        hierarchy_rejection(
                            ctx,
                            a,
                            b,
                            item,
                            source_f,
                            "not (v5_contains_phrase(a, x) and v5_contains_phrase(b, x))",
                        )
                        continue
                kind = "independent_mapping" if observed else "structural_redundancy"
                proposals.append((source_f, x, kind, independent["purity"]))
            if not proposals:
                remaining.append(item)
                hierarchy_rejection(ctx, a, b, item, None, "not proposals")
                continue
            for source_f, x, kind, purity in proposals:
                ctx.hierarchy_audit["hierarchy_waivers"].add(
                    (min(a, b), max(a, b), source_f, target_f, x, y, kind, purity)
                )
        return (matches, conflicts, remaining, checked)

    if ctx.options.trace_titles:
        bridge_diagnostics(ctx, base, patterns, aliases)
        job_diagnostics(ctx, base)
    return check, base


def build_family_check(ctx: JobContext, records, multi_filters, aliases):
    previous_check, base = build_hierarchy_check(ctx, records, multi_filters, aliases)
    families = base.product_families
    raw = base.raw_values
    hierarchy_types = set(ctx.hierarchy_audit["hierarchy_patterns"])

    canonical, evidence = canonical_evidence(base, aliases)

    def original(pid, f):
        return {canonical(f, value) for value in raw.get(pid, {}).get(f, set())}

    # Learn independent family-specific mappings.
    #
    # Never use recovered attributes as training data.
    observations = defaultdict(lambda: defaultdict(set))
    for pid in range(len(ctx.products)):
        for source_f, target_f in hierarchy_types:
            source = original(pid, source_f)
            target = original(pid, target_f)
            if len(source) != 1 or len(target) != 1:
                continue
            if evidence(pid, source_f) != source:
                continue
            if evidence(pid, target_f) != target:
                continue
            x = next(iter(source))
            y = next(iter(target))
            for family in families.get(pid, set()):
                observations[(family, source_f, target_f, x)][y].add(pid)
    ctx.prefix_audit["hierarchy_mapping_count"] = len(observations)

    def check(a, b):
        matches, conflicts, unresolved, checked = previous_check(a, b)
        if conflicts or not unresolved:
            return (matches, conflicts, unresolved, checked)
        shared_families = families.get(a, set()) & families.get(b, set())
        if not shared_families:
            return (matches, conflicts, unresolved, checked)
        confirmed = {f: {canonical(f, value) for value in values} for f, values, points in matches}
        remaining = []
        for item in unresolved:
            target_f, va, vb, reason = item
            if reason != "missing_variant_evidence" or bool(va) == bool(vb):
                remaining.append(item)
                continue
            missing = a if not va else b
            known = b if not va else a
            expected = {canonical(target_f, value) for value in (vb if not va else va)}
            # No replacement of an existing attribute.
            if (
                original(missing, target_f)
                or len(expected) != 1
                or original(known, target_f) != expected
            ):
                remaining.append(item)
                continue
            y = next(iter(expected))
            proposals = []
            rejected = []
            for source_f, values in confirmed.items():
                if (source_f, target_f) not in hierarchy_types or len(values) != 1:
                    continue
                x = next(iter(values))
                if evidence(a, source_f) != {x} or evidence(b, source_f) != {x}:
                    continue
                # At least the known product must
                # contain the original specific value.
                if original(known, source_f) != {x}:
                    rejected.append((source_f, "known_detail_not_original"))
                    continue
                missing_source = original(missing, source_f)
                if missing_source:
                    if missing_source != {x}:
                        rejected.append((source_f, "conflicting_original_detail"))
                        continue
                elif not contains_phrase(ctx, missing, x):
                    rejected.append((source_f, "no_exact_missing_detail"))
                    continue
                support = defaultdict(set)
                for family in shared_families:
                    mapping = observations.get((family, source_f, target_f, x), {})
                    for predicted, pids in mapping.items():
                        support[predicted].update(pids - {a, b})
                support = {value: pids for value, pids in support.items() if pids}
                if set(support) != {y}:
                    rejected.append(
                        (
                            source_f,
                            "missing_or_conflicting_mapping",
                            {value: sorted(pids) for value, pids in support.items()},
                        )
                    )
                    continue
                independent_support = support[y]
                if len(independent_support) < V7_HIERARCHY_MIN_SUPPORT:
                    rejected.append(
                        (source_f, "insufficient_independent_support", len(independent_support))
                    )
                    continue
                proposals.append(
                    {
                        "source_filter": source_f,
                        "source_value": x,
                        "target_filter": target_f,
                        "target_value": y,
                        "support": sorted(independent_support),
                    }
                )
            ctx.prefix_audit["hierarchy_decisions"].append(
                {"pair": (a, b), "unresolved": item, "proposals": proposals, "rejected": rejected}
            )
            if not proposals:
                remaining.append(item)
            else:
                ctx.prefix_audit["hierarchy_completions"].append(
                    {
                        "pair": (a, b),
                        "missing_product": missing,
                        "filter": target_f,
                        "evidence": proposals,
                    }
                )
        # No synthetic specifications.
        # No additional IDF score.
        return (matches, conflicts, remaining, checked)

    return check, base
