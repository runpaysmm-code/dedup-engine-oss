"""Deduplication."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from functools import partial

from dedup_engine.canonical.consolidation import consolidate
from dedup_engine.catalog.attributes import concrete, get_values, new_attr, put_value
from dedup_engine.config.matching import (
    ADAPTIVE_THRESHOLD_SCALE,
    BARE_RE,
    BOOL_TRUE,
    BRAND_NAMES,
    IDF_MULTI_CAP,
    IDF_SINGLE_CAP,
    IDF_THRESHOLD,
    JINA_MARGIN,
    JINA_THRESHOLD,
    MIN_MATCH_RATIO,
    MIN_MATCHED_FILTERS,
    MIN_RANK_GAP,
    RELATIVE_RANK_GAP,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.extraction.automaton import AhoCorasick
from dedup_engine.extraction.title_matches import extract_title_matches
from dedup_engine.extraction.tokenization import tokens
from dedup_engine.learning.patterns import learn_short_patterns, learn_suffix_tokens
from dedup_engine.learning.value_similarity import group_values
from dedup_engine.matching.model_contrast import review_model
from dedup_engine.matching.pair_comparison import compare_pair as _compare_pair
from dedup_engine.matching.ranking import build_rankings, select_mutual_pairs
from dedup_engine.matching.soft_conflicts import (
    adjust_ranking,
    normalize_soft_conflicts,
)
from dedup_engine.matching.variant_builders import (
    build_model_check,
    build_variant_check,
)
from dedup_engine.matching.variant_contrast import (
    review_variant,
    review_variant_recovery,
)
from dedup_engine.matching.variant_hierarchy import build_hierarchy_check
from dedup_engine.matching.variant_resolution import (
    rank_values,
)
from dedup_engine.normalization import text_hygiene
from dedup_engine.normalization.specification_values import (
    annotation_base,
    dynamic_signature,
    filter_unit,
    identifier_key,
    value_type,
)


def run_deduplication(ctx: JobContext, threshold):
    started = time.perf_counter()
    stats = Counter()
    aliases, accepted, blocked = group_values(ctx, threshold)
    stats["value_merges"] = accepted
    stats["value_merges_blocked"] = blocked
    attrs = {pid: {} for pid in range(ctx.offer_count)}
    alias_index = defaultdict(set)
    patterns_by_cat = defaultdict(lambda: defaultdict(set))
    short_patterns = learn_short_patterns(ctx.records, aliases, ctx.products)
    for (f, value), representative in aliases.items():
        cat = f[0]
        alias_index[cat, value].add((f, representative))
        if BARE_RE.fullmatch(value):
            continue
        if len(value) <= 2 and (f, value) not in short_patterns:
            continue
        patterns_by_cat[cat][value].add((f, representative))
    for r in ctx.records:
        pid = r["pid"]
        f = r["filter"]
        if r["boolean"]:
            targets = {
                (target_f, target_v)
                for target_f, target_v in alias_index.get((r["cat"], r["name"]), set())
                if target_f in ctx.multi_filters
            }
            negative = r["value"] == "nu"
            if len(targets) == 1:
                target_f, target_v = next(iter(targets))
                put_value(attrs, pid, target_f, target_v, "boolean_mapping", r["raw_value"], negative)
                stats["boolean_mapped"] += 1
            else:
                put_value(attrs, pid, f, BOOL_TRUE, "original", r["raw_value"], negative)
        else:
            value = aliases[f, r["value"]]
            put_value(attrs, pid, f, value, "list" if r["is_list"] else "original", r["raw_value"])
    original_filters = {pid: set(filters) for pid, filters in attrs.items()}
    frequency = Counter()
    for pid, filters in attrs.items():
        for f, attr in filters.items():
            present, absent = get_values(attr)
            for value in present:
                frequency[f, value] += 1
    idf = {
        (f, value): math.log(len(ctx.category_products[f[0]]) / count)
        for (f, value), count in frequency.items()
    }
    thresholds = {
        cat: min(IDF_THRESHOLD, ADAPTIVE_THRESHOLD_SCALE * math.log(max(len(ids), 2)))
        for cat, ids in ctx.category_products.items()
    }
    brand_filters = {f for f, names in ctx.name_members.items() if names & BRAND_NAMES}
    automatons = {cat: AhoCorasick(patterns) for cat, patterns in patterns_by_cat.items()}
    suffixes = {cat: learn_suffix_tokens(patterns) for cat, patterns in patterns_by_cat.items()}
    title_support = {}
    title_gate = None
    if ctx.options.descriptive_title_gate:
        from dedup_engine.matching.equivalence_gate import DescriptiveTitleGate

        title_gate = DescriptiveTitleGate(ctx.products)
    for pid, product in enumerate(ctx.products):
        cat = ctx.categories[pid]
        title, _ = (text_hygiene(product.get("title") or ""), False)
        if cat not in automatons:
            title_support[pid] = {}
            continue
        found = extract_title_matches(title, automatons[cat], patterns_by_cat[cat], suffixes[cat], stats)
        if title_gate is not None:
            found, removed = title_gate.prune(pid, found, original_filters[pid])
            stats["descriptive_title_recoveries_blocked"] += removed
        title_support[pid] = found
        allowed = set()
        for other in ctx.neighbors[pid]:
            allowed.update(original_filters[other])
        for f, values in found.items():
            if f in original_filters[pid]:
                continue
            if f not in allowed:
                continue
            if f not in ctx.multi_filters and len(values) > 1:
                stats["title_single_ambiguity"] += 1
                continue
            for value in sorted(values):
                put_value(attrs, pid, f, value, "title", product.get("title"))
                stats["title_recovered"] += 1
    effective = defaultdict(dict)
    internal_conflicts = defaultdict(list)
    uncertain_filters = defaultdict(set)
    for pid, filters in attrs.items():
        for f, attr in filters.items():
            present, absent = get_values(attr)
            effective[pid][f] = (present, absent)
            if present & absent or (BOOL_TRUE in absent and present):
                internal_conflicts[pid].append(f)
            elif f not in ctx.multi_filters and len(concrete(present)) > 1:
                uncertain_filters[pid].add(f)
    stats["internal_conflict_products"] = len(internal_conflicts)
    stats["uncertain_attributes"] = sum((len(values) for values in uncertain_filters.values()))
    if ctx.discover:
        variant_check, _ = build_hierarchy_check(ctx, ctx.records, ctx.multi_filters, aliases)
        post_compare = lambda a, b, result: result
    elif ctx.seed:
        variant_check, _ = build_model_check(ctx, ctx.records, ctx.multi_filters, aliases)
        post_compare = partial(review_model, ctx)
    else:
        variant_check, _ = build_variant_check(ctx, ctx.records, ctx.multi_filters, aliases)
        post_compare = (
            partial(review_variant_recovery, ctx) if ctx.experimental else partial(review_variant, ctx)
        )
    from dedup_engine.matching.numeric_variant_guard import NumericVariantEvidence

    numeric_guard = NumericVariantEvidence(ctx.products, ctx.records, filter_unit)
    learned_numeric_roles = ctx.stage["name"] in {
        "BASELINE",
        "HISTORICAL_VARIANT_RESTORE",
        "HISTORICAL_DESCRIPTION_RESTORE",
        "HISTORICAL_NUMERIC_RESTORE",
    }
    variant_post = None
    if ctx.stage["name"] in {
        "HISTORICAL_VARIANT_RESTORE",
        "HISTORICAL_DESCRIPTION_RESTORE",
        "HISTORICAL_NUMERIC_RESTORE",
    }:
        from dedup_engine.matching.variant_evidence import build_variant_postprocessor

        variant_post, variant_audit = build_variant_postprocessor(
            ctx, ctx.results["BASELINE"], numeric_guard
        )
    normalizer = partial(normalize_soft_conflicts, ctx)
    description_post = None
    description_events = None
    if ctx.stage["name"] in {"HISTORICAL_DESCRIPTION_RESTORE", "HISTORICAL_NUMERIC_RESTORE"}:
        from dedup_engine.matching.description_compatibility import (
            build_pair_postprocessor,
            preserve_prior_hard_conflict,
        )

        state = ctx.variant_state
        description_post, description_events = build_pair_postprocessor(
            ctx.historical_description_relations,
            state["raw"],
            state["signatures"],
            idf,
            partial(rank_values, ctx),
            JINA_THRESHOLD,
            IDF_SINGLE_CAP,
        )
    numeric_post = None
    if ctx.stage["name"] == "HISTORICAL_NUMERIC_RESTORE":
        from dedup_engine.learning.numeric_structure import learn_numeric_structure
        from dedup_engine.matching.numeric_structure import build_numeric_postprocessor

        snapshot = learn_numeric_structure(
            ctx.products, ctx.records, ctx.variant_state["signatures"], ctx.seed_pairs
        )
        numeric_post, numeric_events, numeric_diagnostics = build_numeric_postprocessor(
            snapshot, ctx.products, IDF_SINGLE_CAP
        )
        print(
            "HISTORICAL_NUMERIC_RULES",
            len(snapshot.relations),
            sum(len(v) for v in snapshot.rules.values()),
            flush=True,
        )

    def compare(a, b):
        result = _compare_pair(
            a,
            b,
            ctx.stores,
            ctx.categories,
            internal_conflicts,
            effective,
            variant_check,
            aliases,
            ctx.value_variant_learning,
            idf,
            IDF_SINGLE_CAP,
            brand_filters,
            BOOL_TRUE,
            uncertain_filters,
            concrete,
            ctx.multi_filters,
            IDF_MULTI_CAP,
            title_support,
            value_type,
            dynamic_signature,
            identifier_key,
            annotation_base,
            normalizer,
            MIN_MATCHED_FILTERS,
            thresholds,
            MIN_MATCH_RATIO,
            post_compare,
        )
        result = numeric_guard.apply(a, b, result, include_learned=learned_numeric_roles)
        if description_events is not None:
            prior = ctx.results["HISTORICAL_VARIANT_RESTORE"]["pair_results"].get(tuple(sorted((a, b))))
            result = preserve_prior_hard_conflict(result, prior)
        result = variant_post(a, b, result) if variant_post is not None else result
        result = description_post(a, b, result) if description_post is not None else result
        return numeric_post(a, b, result) if numeric_post is not None else result

    evaluations = {}
    for a, b in sorted(ctx.simple_candidate_pairs):
        result = compare(a, b)
        evaluations[a, b] = result
        stats[result["status"]] += 1
    competitor_changes = {}
    if variant_post is not None and ctx.options.restore_variant_competitor_contrast:
        from dedup_engine.matching.variant_competitor import apply_competitor_contrast

        competitor_changes = apply_competitor_contrast(
            evaluations, variant_audit, ctx.variant_state, ctx.stores, ctx.categories, numeric_guard
        )
        for pair, evidence in competitor_changes.items():
            old = evaluations[pair]
            stats[old["status"]] -= 1
            stats["variant_contrast_review"] += 1
            evaluations[pair] = dict(old, status="variant_contrast_review", competitor_contrast=evidence)
        print("VARIANT_COMPETITOR_CONTRAST", len(competitor_changes), flush=True)
    if learned_numeric_roles:
        print(
            "NUMERIC_VARIANT_ROLES",
            [(k, len(v)) for k, v in sorted(numeric_guard.roles.items())],
            flush=True,
        )
        print("NUMERIC_VARIANT_REJECTIONS", len(numeric_guard.audit), flush=True)
    if variant_post is not None:
        print("HISTORICAL_VARIANT_EVENTS", dict(Counter(x["kind"] for x in variant_audit)), flush=True)
    if description_events is not None:
        print("HISTORICAL_DESCRIPTION_EVENTS", len(description_events), flush=True)
    if numeric_post is not None:
        print("HISTORICAL_NUMERIC_EVENTS", len(numeric_events), dict(numeric_diagnostics), flush=True)
    rankings = build_rankings(evaluations, ctx.stores)
    rank_args = (partial(adjust_ranking, ctx), MIN_RANK_GAP, RELATIVE_RANK_GAP)
    mutual_pairs, ambiguous = select_mutual_pairs(
        rankings, evaluations, ctx.simple_candidate_pairs, ctx.stores, stats, *rank_args
    )

    def group_compare(a, b):
        pair = tuple(sorted((a, b)))
        if pair in competitor_changes or evaluations.get(pair, {}).get("second_pass"):
            return evaluations[pair]
        return compare(a, b)

    review = None
    second_pass = {}
    if variant_post is not None and ctx.options.variant_second_pass:
        from dedup_engine.matching.second_pass import resolve_isolated

        def review(groups, valid_group):
            return resolve_isolated(
                groups,
                valid_group,
                evaluations,
                ctx.variant_state,
                numeric_guard,
                ctx.stores,
                variant_audit,
                JINA_THRESHOLD,
                JINA_MARGIN,
                rank_args,
                mutual_pairs,
                ambiguous,
                stats,
                second_pass,
            )

    approved, canonicals, merged_members = consolidate(
        mutual_pairs,
        ambiguous,
        stats,
        ctx.stores,
        effective,
        BOOL_TRUE,
        group_compare,
        ctx.offer_count,
        ctx.products,
        tokens,
        attrs,
        new_attr,
        get_values,
        ctx.multi_filters,
        concrete,
        internal_conflicts,
        review=review,
    )
    duration = time.perf_counter() - started
    return {
        "stats": dict(stats),
        "canonical_products": canonicals,
        "pair_results": evaluations,
        "rankings": rankings,
        "mutual_pairs": mutual_pairs,
        "aliases": aliases,
        "approved_groups": approved,
        "second_pass": second_pass,
        "time": duration,
        "review_title_support": title_support if learned_numeric_roles else {},
        "variant_facet_events": tuple(ev for ev in variant_audit if ev.get("kind") == "variant_recovery")
        if variant_post is not None
        else (),
    }
