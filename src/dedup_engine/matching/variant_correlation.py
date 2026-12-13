"""Variant correlation."""

from __future__ import annotations

from collections import defaultdict
from itertools import product as _variant_cartesian_product

from dedup_engine.config.matching import MIN_CORRELATION_SUPPORT
from dedup_engine.core.job_context import JobContext
from dedup_engine.matching.variant_detection import build_variant_detector


def build_correlation_check(ctx: JobContext, records, multi_filters, aliases):
    base_check = build_variant_detector(ctx, records, multi_filters, aliases)
    raw_values = base_check.raw_values
    family_variants = base_check.family_variants
    product_families = base_check.product_families
    get_evidence = base_check.get_evidence

    def canonical(f, value):
        return aliases.get((f, value), value)

    def canonical_set(f, values):
        return {canonical(f, value) for value in values}

    # A. Collect original products by learned family.
    family_members = defaultdict(set)
    for pid, families in product_families.items():
        for family in families:
            family_members[family].add(pid)
    correlations = {}
    # B. Learn conditional dependencies.
    for family, members in family_members.items():
        filters = family_variants[family]
        for source_f, target_f in _variant_cartesian_product(sorted(filters), repeat=2):
            if source_f == target_f:
                continue
            observations = defaultdict(set)
            supporting_products = defaultdict(set)
            for pid in members:
                source_values = raw_values[pid].get(source_f, set())
                target_values = raw_values[pid].get(target_f, set())
                if len(source_values) != 1 or len(target_values) != 1:
                    continue
                # Do not learn from an internally
                # disputed original attribute.
                if not get_evidence(pid, source_f) or not get_evidence(pid, target_f):
                    continue
                source_value = canonical(source_f, next(iter(source_values)))
                target_value = canonical(target_f, next(iter(target_values)))
                observations[source_value].add(target_value)
                supporting_products[source_value].add(pid)
            # Avoid learning trivial constant relations.
            if len(observations) < 2:
                continue
            all_targets = set().union(*observations.values())
            if len(all_targets) < 2:
                continue
            mapping = {}
            for source_value, target_values in observations.items():
                if len(target_values) != 1:
                    continue
                support = len(supporting_products[source_value])
                if support < MIN_CORRELATION_SUPPORT:
                    continue
                mapping[source_value] = {"target": next(iter(target_values)), "support": support}
            if mapping:
                correlations[(family, source_f, target_f)] = mapping
                ctx.value_audit["learned_correlations"].append((family, source_f, target_f, mapping))

    # 6. ADAPTIVE VARIANT EVIDENCE
    def check(a, b):
        (matches, conflicts, unresolved, checked) = base_check(a, b)
        # Never compensate an explicit conflict.
        if conflicts:
            return matches, conflicts, unresolved, checked
        shared_families = product_families[a] & product_families[b]
        if not shared_families:
            return matches, conflicts, unresolved, checked
        confirmed_matches = {
            f: canonical_set(f, values)
            for f, values, points in matches
            if len(canonical_set(f, values)) == 1
        }
        remaining = []
        for item in unresolved:
            f, va, vb, reason = item
            if reason != "missing_variant_evidence":
                remaining.append(item)
                continue
            # Only compensate one genuinely missing value.
            if bool(va) == bool(vb):
                remaining.append(item)
                continue
            missing_pid = a if not va else b
            known = vb if not va else va
            # Never compensate contradictory original data.
            if raw_values[missing_pid].get(f):
                remaining.append(item)
                continue
            expected = canonical_set(f, known)
            if len(expected) != 1:
                remaining.append(item)
                continue
            justified = False
            for source_f, source_values in confirmed_matches.items():
                if source_f == f:
                    continue
                source_value = next(iter(source_values))
                predictions = []
                for family in shared_families:
                    mapping = correlations.get((family, source_f, f), {})
                    information = mapping.get(source_value)
                    if information:
                        predictions.append(information["target"])
                if not predictions:
                    continue
                if set(predictions) != expected:
                    continue
                justified = True
                ctx.value_audit["correlation_waivers"].add(
                    (min(a, b), max(a, b), f, source_f, source_value, next(iter(expected)))
                )
                break
            if not justified:
                remaining.append(item)
        # No additional IDF for compensated values.
        # No synthetic specification is persisted.
        # Only the redundant unresolved requirement
        # is removed from this pair's decision.
        return matches, conflicts, remaining, checked

    return check, base_check
