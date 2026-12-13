"""Variant detection."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from dedup_engine.config.global_config import NEGATIONS
from dedup_engine.config.matching import (
    BARE_RE,
    IDF_SINGLE_CAP,
    JINA_MARGIN,
    JINA_THRESHOLD,
    MAX_SPAN_TOKENS,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.extraction.automaton import AhoCorasick
from dedup_engine.extraction.title_recovery import title_recovery
from dedup_engine.extraction.tokenization import tokens
from dedup_engine.learning.patterns import learn_suffix_tokens
from dedup_engine.matching.semantic_values import cosine, ensure_embeddings
from dedup_engine.normalization import text_hygiene
from dedup_engine.normalization.specification_values import (
    dynamic_signature,
    value_type,
)


@dataclass(frozen=True)
class VariantDetector:
    check: Callable
    get_evidence: Callable
    raw_values: dict
    product_families: dict
    family_variants: dict

    def __call__(self, a, b):
        return self.check(a, b)


def build_variant_detector(ctx: JobContext, records, multi_filters, aliases):
    raw_values = defaultdict(lambda: defaultdict(set))
    catalog = defaultdict(lambda: defaultdict(set))
    values_by_f = defaultdict(set)
    for record in records:
        if record["boolean"]:
            continue
        f = record["filter"]
        if f in multi_filters:
            continue
        value = record["value"]
        pid = record["pid"]
        raw_values[pid][f].add(value)
        values_by_f[f].add(value)
        if len(value) <= 2:
            continue
        if BARE_RE.fullmatch(value):
            continue
        catalog[f[0]][value].add((f, value))
    automatons = {cat: AhoCorasick(patterns) for cat, patterns in catalog.items()}
    suffixes = {cat: learn_suffix_tokens(patterns) for cat, patterns in catalog.items()}
    normalized_titles = {}
    exact_values = defaultdict(lambda: defaultdict(set))
    exact_positions = defaultdict(lambda: defaultdict(list))
    title_confirmed = defaultdict(set)
    # A. Extract original title evidence
    for pid, product in enumerate(ctx.products):
        cat = ctx.categories[pid]
        title, _ = (text_hygiene(product.get("title") or ""), False)
        normalized_titles[pid] = title
        if cat not in automatons:
            continue
        found = defaultdict(list)
        for left, right, pattern in automatons[cat].search(title):
            if left > 0 and title[left - 1].isalnum():
                continue
            if right < len(title) and title[right].isalnum():
                continue
            previous = tokens(title[:left])[-4:]
            if set(previous) & NEGATIONS:
                continue
            for f, value in catalog[cat][pattern]:
                following = tokens(title[right:])
                if following and re.search(r"\d", pattern) and following[0] in suffixes[cat][f]:
                    continue
                found[f].append((left, right, value))
        for f, matches in found.items():
            matches.sort(key=lambda x: (-(x[1] - x[0]), x[0], x[2]))
            selected = []
            for left, right, value in matches:
                if any(left < r and right > l for l, r, _ in selected):
                    continue
                selected.append((left, right, value))
            values = {value for _, _, value in selected}
            if len(values) != 1:
                continue
            exact_values[pid][f].update(values)
            exact_positions[pid][f] = selected
            if values == raw_values[pid].get(f, set()):
                title_confirmed[f].add(pid)
    # B. Learn product families
    merchant_families = defaultdict(set)
    for pid, filters in raw_values.items():
        for f, values in filters.items():
            if len(values) != 1:
                continue
            value = next(iter(values))
            if value_type(value) != "identifier":
                continue
            if len(value) < 3:
                continue
            if not any(c.isalpha() for c in value):
                continue
            if not re.search(r"\d", value):
                continue
            if value not in exact_values[pid].get(f, set()):
                continue
            anchor = (f, value)
            merchant_families[(ctx.stores[pid], anchor)].add(pid)
    family_variants = defaultdict(set)
    family_values = defaultdict(lambda: defaultdict(set))
    variant_contrasts = defaultdict(set)
    variant_examples = defaultdict(set)
    # C. Learn which attributes distinguish variants
    for (store, anchor), members in merchant_families.items():
        if len(members) < 2:
            continue
        anchor_filter, _ = anchor
        observed = defaultdict(set)
        for pid in members:
            for f, values in raw_values[pid].items():
                if f == anchor_filter:
                    continue
                if len(values) != 1:
                    continue
                observed[f].update(values)
        for f, values in observed.items():
            family_values[anchor][f].update(values)
            if len(values) < 2:
                continue
            if len(title_confirmed[f]) < 2:
                continue
            family_variants[anchor].add(f)
            variant_examples[f].update(values)
            # Distinct values observed in one merchant
            # and one product family remain distinct.
            for a, b in combinations(sorted(values), 2):
                variant_contrasts[f].add((a, b))
    learned_filters = set()
    for filters in family_variants.values():
        learned_filters.update(filters)
    product_families = defaultdict(set)
    for pid in range(len(ctx.products)):
        for f, values in exact_values[pid].items():
            original = raw_values[pid].get(f, set())
            if original and original != values:
                continue
            for value in values:
                anchor = (f, value)
                if anchor in family_variants:
                    product_families[pid].add(anchor)
    # D. Collect unknown title fragments
    semantic_jobs = []
    new_texts = set()
    inferred_values = defaultdict(lambda: defaultdict(set))
    for pid in range(len(ctx.products)):
        title = normalized_titles[pid]
        required = set()
        allowed_values = defaultdict(set)
        for anchor in product_families[pid]:
            for f in family_variants[anchor]:
                required.add(f)
                allowed_values[f].update(family_values[anchor][f])
        if not required:
            continue
        anchor_positions = []
        for anchor_f, anchor_value in product_families[pid]:
            anchor_positions.extend(
                (left, right)
                for left, right, value in exact_positions[pid][anchor_f]
                if value == anchor_value
            )
        words = list(re.finditer(r"[^\W_]+", title))
        fragments = set()
        for i in range(len(words)):
            for size in range(1, MAX_SPAN_TOKENS + 1):
                j = i + size - 1
                if j >= len(words):
                    break
                left = words[i].start()
                right = words[j].end()
                fragment = title[left:right]
                # Numeric identifiers are never
                # resolved through fuzzy text matching.
                if re.search(r"\d", fragment):
                    continue
                if len(fragment) <= 2:
                    continue
                if any(left < r and right > l for l, r in anchor_positions):
                    continue
                previous = tokens(title[:left])[-4:]
                if set(previous) & NEGATIONS:
                    continue
                fragments.add(fragment)
        for f in required:
            # Original specifications have priority.
            if raw_values[pid].get(f):
                continue
            existing = exact_values[pid].get(f, set())
            if len(existing) == 1:
                inferred_values[pid][f].update(existing)
                continue
            targets = {value for value in allowed_values[f] if value_type(value) == "text"}
            if not targets or not fragments:
                continue
            # Other observed values act as
            # competing semantic alternatives.
            competitors = {value for value in values_by_f[f] if value_type(value) == "text"}
            if len(competitors) < 2:
                continue
            semantic_jobs.append((pid, f, sorted(fragments), sorted(competitors), targets))
            new_texts.update(fragments)
            new_texts.update(competitors)
    # One batched embedding pass.
    # Existing vectors are reused.
    ensure_embeddings(ctx, new_texts)
    semantic_audit = []
    semantic_ambiguous = 0
    # E. Automatic multilingual semantic matching
    for pid, f, fragments, competitors, targets in semantic_jobs:
        fragment_matrix = np.stack([ctx.embedding_cache[text] for text in fragments])
        competitor_matrix = np.stack([ctx.embedding_cache[value] for value in competitors])
        similarities = fragment_matrix @ competitor_matrix.T
        best_fragment_indices = similarities.argmax(axis=0)
        ranked = []
        for col, value in enumerate(competitors):
            row = best_fragment_indices[col]
            score = float(similarities[row, col])
            ranked.append((score, value, fragments[row]))
        ranked.sort(key=lambda x: (-x[0], x[1], x[2]))
        best_score, best_value, best_fragment = ranked[0]
        second_score = ranked[1][0]
        gap = best_score - second_score
        if best_score < JINA_THRESHOLD or gap < JINA_MARGIN or best_value not in targets:
            semantic_ambiguous += 1
            continue
        inferred_values[pid][f].add(best_value)
        semantic_audit.append(
            {
                "pid": pid,
                "filter": f,
                "fragment": best_fragment,
                "value": best_value,
                "similarity": best_score,
                "gap": gap,
            }
        )
    # F. Original priority and evidence retrieval
    title_recovery(
        ctx, semantic_jobs, inferred_values, aliases, variant_contrasts, product_families, raw_values
    )

    def get_evidence(pid, f):
        original = raw_values[pid].get(f, set())
        exact = exact_values[pid].get(f, set())
        if original:
            if len(original) != 1:
                return set()
            if exact and original != exact:
                a = next(iter(original))
                b = next(iter(exact))
                if tuple(sorted((a, b))) in (variant_contrasts[f]):
                    return set()
            return original
        inferred = inferred_values[pid].get(f, set())
        if len(inferred) == 1:
            return inferred
        if len(exact) == 1:
            return exact
        return set()

    frequency = Counter()
    for pid, filters in raw_values.items():
        for f, values in filters.items():
            for value in values:
                frequency[(f, value)] += 1

    def lexical_idf(f, value):
        count = frequency.get((f, value), 0)
        if not count:
            return 0.0
        return math.log(len(ctx.category_products[f[0]]) / count)

    # G. Variant Conflict Guard
    def check(a, b):
        required = set()
        families = product_families[a] | product_families[b]
        for anchor in families:
            required.update(family_variants[anchor])
        optional = {
            f
            for f in learned_filters
            if (f[0] == ctx.categories[a] and get_evidence(a, f) and get_evidence(b, f))
        }
        checked = required | optional
        matches = []
        conflicts = []
        unresolved = []
        for f in sorted(checked):
            va = get_evidence(a, f)
            vb = get_evidence(b, f)
            if not va or not vb:
                if f in required:
                    unresolved.append((f, sorted(va), sorted(vb), "missing_variant_evidence"))
                continue
            x = next(iter(va))
            y = next(iter(vb))
            equivalent = x == y
            key = tuple(sorted((x, y)))
            if not equivalent:
                if key in variant_contrasts[f]:
                    conflicts.append((f, x, y, "same_store_variant_contrast"))
                    continue
                if dynamic_signature(x) != (dynamic_signature(y)):
                    conflicts.append((f, x, y, "numeric_variant_conflict"))
                    continue
                # Preserve distinct numeric identifiers.
                if dynamic_signature(x) or dynamic_signature(y):
                    conflicts.append((f, x, y, "identifier_variant_conflict"))
                    continue
                # Reuse safe semantic groups learned
                # from original specifications.
                cx = aliases.get((f, x), x)
                cy = aliases.get((f, y), y)
                equivalent = cx == cy
                if not equivalent:
                    similarity = cosine(ctx, x, y)
                    if similarity >= JINA_THRESHOLD:
                        unresolved.append((f, x, y, "uncertain_semantic_equivalence"))
                    else:
                        conflicts.append((f, x, y, "variant_conflict"))
                    continue
            points = min(lexical_idf(f, x), lexical_idf(f, y), IDF_SINGLE_CAP)
            matches.append((f, [x, y], points))
        return (matches, conflicts, unresolved, checked)

    return VariantDetector(check, get_evidence, raw_values, product_families, family_variants)
