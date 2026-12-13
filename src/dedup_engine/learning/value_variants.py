"""Value variants."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from itertools import product as _variant_cartesian_product

from dedup_engine.config.global_config import NEGATIONS
from dedup_engine.config.matching import (
    CONTEXT_MIN_MATCHES,
    CONTEXT_MIN_RATIO,
    JINA_THRESHOLD,
    MIN_CONTEXT_MATCHES,
    MIN_CONTEXT_RATIO,
    MIN_PATTERN_CORES,
    MIN_STYLE_FAMILIES,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.extraction.automaton import AhoCorasick
from dedup_engine.extraction.tokenization import tokens
from dedup_engine.learning.patterns import learn_suffix_tokens
from dedup_engine.matching.identifier_contrast import (
    identifier_difference,
    shared_store_contrast,
    split_identifier_annotation,
)
from dedup_engine.normalization import text_hygiene
from dedup_engine.normalization.specification_values import (
    dynamic_signature,
    identifier_key,
    value_type,
)


def learn_value_patterns(ctx: JobContext):
    learned_patterns = defaultdict(set)
    protected_tokens = defaultdict(set)
    protected_operations = defaultdict(set)
    style_candidates = {}
    allowed_pairs = set()
    rejected = []
    # A. Learn actual contrasts within each store.
    buckets = defaultdict(set)
    for f, values in ctx.values_by_filter.items():
        for value in values:
            if value_type(value) != "identifier":
                continue
            base, annotations = split_identifier_annotation(value)
            signature = dynamic_signature(base)
            if signature:
                buckets[(f, signature)].add(value)
    for (f, signature), values in buckets.items():
        for a, b in combinations(sorted(values), 2):
            if not shared_store_contrast(ctx, f, a, b):
                continue
            difference = identifier_difference(a, b)
            if difference is None:
                continue
            for operation in difference["operations"]:
                protected_operations[f].add(operation)
                kind, parts = operation
                if kind in {"prefix", "suffix"}:
                    protected_tokens[f].update(parts)
    # B. Evaluate Jina proposals.
    for f, edges in ctx.value_edges.items():
        for score, a, b in edges:
            if score < JINA_THRESHOLD:
                continue
            if value_type(a) != "identifier" or value_type(b) != "identifier":
                continue
            difference = identifier_difference(a, b)
            if difference is None:
                continue
            pair_key = (f, *sorted((a, b)))
            if shared_store_contrast(ctx, f, a, b):
                rejected.append((f, a, b, score, "same_store_contrast"))
                continue
            operations = difference["operations"]
            conflict = any(operation in protected_operations[f] for operation in operations)
            token_conflict = any(
                token in protected_tokens[f]
                for kind, parts in operations
                if kind in {"prefix", "suffix"}
                for token in parts
            )
            if conflict or token_conflict:
                rejected.append((f, a, b, score, "learned_variant_marker"))
                continue
            style_candidates[pair_key] = {**difference, "score": score}
    # C. Build original context evidence.
    context = defaultdict(lambda: defaultdict(set))
    for record in ctx.records:
        if record["boolean"]:
            continue
        context[record["pid"]][record["filter"]].add(record["value"])
    # Each proposal must receive support from
    # other original specifications.
    support = defaultdict(set)
    for a, b in sorted(ctx.simple_candidate_pairs):
        if ctx.stores[a] == ctx.stores[b]:
            continue
        if ctx.categories[a] != ctx.categories[b]:
            continue
        common = context[a].keys() & context[b].keys()
        comparable = []
        for f in common:
            va = context[a][f]
            vb = context[b][f]
            if len(va) != 1 or len(vb) != 1:
                continue
            comparable.append((f, next(iter(va)), next(iter(vb))))
        equal_count = sum(x == y for f, x, y in comparable)
        if equal_count < MIN_CONTEXT_MATCHES:
            continue
        ratio = equal_count / max(1, len(comparable) - 1)
        if ratio < MIN_CONTEXT_RATIO:
            continue
        store_pair = tuple(sorted((ctx.stores[a], ctx.stores[b])))
        for f, x, y in comparable:
            if x == y:
                continue
            key = (f, *sorted((x, y)))
            if key not in style_candidates:
                continue
            support[key].add(store_pair)
    # D. Learn repeated formatting patterns.
    pattern_examples = defaultdict(lambda: defaultdict(set))
    for key, store_pairs in support.items():
        f, a, b = key
        candidate = style_candidates[key]
        for store_pair in store_pairs:
            pattern_key = (f, candidate["operations"], store_pair)
            numeric_core = candidate["numeric_core"]
            pattern_examples[pattern_key][numeric_core].add(key)
    for pattern, examples in pattern_examples.items():
        # Reject ambiguous alternatives within
        # the same numeric family.
        unique_examples = {
            numeric_core: next(iter(keys)) for numeric_core, keys in examples.items() if len(keys) == 1
        }
        if len(unique_examples) < MIN_STYLE_FAMILIES:
            continue
        learned_patterns[pattern].update(unique_examples.keys())
        allowed_pairs.update(unique_examples.values())
    # E. Keep unsupported proposals separate.
    for key, candidate in style_candidates.items():
        if key in allowed_pairs:
            continue
        f, a, b = key
        rejected.append((f, a, b, candidate["score"], "insufficient_independent_evidence"))
    return {
        "allowed_pairs": allowed_pairs,
        "learned_patterns": dict(learned_patterns),
        "protected_tokens": dict(protected_tokens),
        "protected_operations": dict(protected_operations),
        "candidates": style_candidates,
        "rejected": rejected,
        "support": dict(support),
    }


def build_title_anchors(ctx: JobContext):
    patterns = defaultdict(lambda: defaultdict(set))
    for f, values in ctx.values_by_filter.items():
        for value in values:
            if value_type(value) != "identifier":
                continue
            if len(value) < 5:
                continue
            if not re.search(r"\d", value):
                continue
            patterns[f[0]][value].add((f, value))
    automatons = {cat: AhoCorasick(dictionary) for cat, dictionary in patterns.items()}
    suffixes = {cat: learn_suffix_tokens(dictionary) for cat, dictionary in patterns.items()}
    output = defaultdict(set)
    for pid, raw_product in enumerate(ctx.products):
        cat = ctx.categories[pid]
        if cat not in automatons:
            continue
        title, _ = (text_hygiene(raw_product.get("title") or ""), False)
        found = defaultdict(set)
        for left, right, pattern in automatons[cat].search(title):
            if left > 0 and title[left - 1].isalnum():
                continue
            if right < len(title) and title[right].isalnum():
                continue
            if set(tokens(title[:left])[-4:]) & NEGATIONS:
                continue
            following = tokens(title[right:])
            for f, value in patterns[cat][pattern]:
                if following and following[0] in suffixes[cat][f]:
                    continue
                found[f].add(value)
        for f, values in found.items():
            max_length = max(map(len, values))
            longest = {value for value in values if len(value) == max_length}
            if len(longest) == 1:
                output[pid].add((f, next(iter(longest))))
    return output


def learn_dynamic_value_variants(ctx: JobContext):
    learning = learn_value_patterns(ctx)
    allowed = learning["allowed_pairs"]
    proposals = {}
    original_context = defaultdict(lambda: defaultdict(set))
    for record in ctx.records:
        if not record["boolean"]:
            original_context[record["pid"]][record["filter"]].add(record["value"])
    title_anchors = build_title_anchors(ctx)
    # A. Gather all eligible semantic proposals.
    for f, edges in ctx.value_edges.items():
        for score, a, b in edges:
            if score < 0.84:
                continue
            if value_type(a) != "identifier" or value_type(b) != "identifier":
                continue
            difference = identifier_difference(a, b)
            if difference is None:
                continue
            key = (f, *sorted((a, b)))
            contrast = shared_store_contrast(ctx, f, a, b)
            operations = difference["operations"]
            pure_annotation = all(kind == "annotation" for kind, parts in operations)
            pure_prefix = all(kind == "prefix" for kind, parts in operations)
            coobserved = bool(ctx.value_presence[(f, a)] & ctx.value_presence[(f, b)])
            # Same-store differences are not
            # automatically interpreted as aliases.
            #
            # Only a co-observed prefix can enter
            # additional contextual validation.
            if contrast and not (pure_prefix and coobserved):
                continue
            protected = any(
                token in learning["protected_tokens"].get(f, set())
                for kind, parts in operations
                if kind in {"prefix", "suffix"}
                for token in parts
            )
            if protected and not (pure_prefix and coobserved):
                continue
            proposals[key] = {
                **difference,
                "score": score,
                "pure_annotation": pure_annotation,
                "same_store_contrast": contrast,
                "coobserved": coobserved,
            }

    # B. Weighted context evidence.
    def rarity(f, value):
        frequency = len(ctx.value_presence.get((f, value), set()))
        if not frequency:
            return 0.25
        total = len(ctx.category_products[f[0]])
        return max(0.25, min(3.0, math.log(total / frequency)))

    context_support = defaultdict(dict)
    for a, b in sorted(ctx.simple_candidate_pairs):
        if ctx.stores[a] == ctx.stores[b]:
            continue
        if ctx.categories[a] != ctx.categories[b]:
            continue
        ca = original_context[a]
        cb = original_context[b]
        common = ca.keys() & cb.keys()
        comparable = []
        for f in common:
            if len(ca[f]) != 1 or len(cb[f]) != 1:
                continue
            x = next(iter(ca[f]))
            y = next(iter(cb[f]))
            weight = max(rarity(f, x), rarity(f, y))
            comparable.append((f, x, y, weight))
        shared_anchors = title_anchors[a] & title_anchors[b]
        # Validate title anchors against original
        # specifications whenever available.
        shared_anchors = {
            (f, value)
            for f, value in shared_anchors
            if (not ca.get(f) or value in ca[f]) and (not cb.get(f) or value in cb[f])
        }
        total_weight = sum(weight for _, _, _, weight in comparable)
        matched_weight = sum(weight for _, x, y, weight in comparable if x == y)
        exact_matches = sum(x == y for _, x, y, _ in comparable)
        if exact_matches < CONTEXT_MIN_MATCHES:
            continue
        store_pair = tuple(sorted((ctx.stores[a], ctx.stores[b])))
        for f, x, y, weight in comparable:
            if x == y:
                continue
            key = (f, *sorted((x, y)))
            if key not in proposals:
                continue
            independent_anchors = {anchor for anchor in shared_anchors if anchor[0] != f}
            if not independent_anchors:
                continue
            denominator = total_weight - weight
            if denominator <= 0:
                continue
            ratio = matched_weight / denominator
            if ratio < CONTEXT_MIN_RATIO:
                continue
            previous = context_support[key].get(store_pair)
            evidence = {
                "ratio": ratio,
                "matches": exact_matches,
                "anchors": independent_anchors,
                "products": (a, b),
            }
            if previous is None or ratio > previous["ratio"]:
                context_support[key][store_pair] = evidence
    ctx.value_audit["context_supported_pairs"] = len(context_support)
    # C. Reuse already validated descriptive patterns.
    known_patterns = set(learning["learned_patterns"])

    def observed_store_pairs(f, a, b):
        return {
            tuple(sorted((sa, sb)))
            for sa, sb in _variant_cartesian_product(ctx.value_stores[(f, a)], ctx.value_stores[(f, b)])
            if sa != sb
        }

    def approve(key, reason):
        if key in allowed:
            return
        allowed.add(key)
        learning["candidates"][key] = proposals[key]
        ctx.value_audit["new_value_pairs"][key] = reason

    for key, proposal in proposals.items():
        f, a, b = key
        if not proposal["pure_annotation"]:
            continue
        if proposal["same_store_contrast"]:
            continue
        base_a, ann_a = split_identifier_annotation(a)
        base_b, ann_b = split_identifier_annotation(b)
        # Only exact identifier cores.
        # Conflicting explicit annotations remain separate.
        if identifier_key(base_a) != identifier_key(base_b):
            continue
        if ann_a and ann_b and ann_a != ann_b:
            continue
        for store_pair in observed_store_pairs(f, a, b):
            pattern = (f, proposal["operations"], store_pair)
            if pattern in known_patterns:
                approve(key, "learned_annotation_reuse")
                break
    # D. Learn additional descriptive patterns.
    pattern_members = defaultdict(set)
    for key, support in context_support.items():
        f, a, b = key
        proposal = proposals[key]
        for store_pair in support:
            pattern_members[(f, proposal["operations"], store_pair)].add(key)
    for pattern, keys in pattern_members.items():
        f, operations, store_pair = pattern
        # Prevent one value from mapping to multiple
        # competing identifiers within one pattern.
        partner_counts = Counter()
        for _, a, b in keys:
            partner_counts[a] += 1
            partner_counts[b] += 1
        unique_keys = {
            key for key in keys if (partner_counts[key[1]] == 1 and partner_counts[key[2]] == 1)
        }
        cores = {proposals[key]["core"] for key in unique_keys}
        numeric_cores = {proposals[key]["numeric_core"] for key in unique_keys}
        if len(cores) < MIN_PATTERN_CORES:
            continue
        # Ordinary new patterns require repetition
        # across independent numeric cores.
        independent_pattern = len(numeric_cores) >= MIN_PATTERN_CORES
        # Composite descriptions may reuse an already
        # validated annotation operation.
        annotation_operations = tuple(op for op in operations if op[0] == "annotation")
        known_annotation = (
            bool(annotation_operations) and (f, annotation_operations, store_pair) in known_patterns
        )
        anchor_examples = set()
        for key in unique_keys:
            anchor_examples.update(context_support[key][store_pair]["anchors"])
        composite_pattern = known_annotation and len(anchor_examples) >= MIN_PATTERN_CORES
        if not (independent_pattern or composite_pattern):
            continue
        learning["learned_patterns"][pattern] = numeric_cores
        for key in unique_keys:
            approve(key, "context_supported_descriptive_pattern")
    # E. Update the original audit.
    learning["rejected"] = [
        entry
        for entry in learning["rejected"]
        if (entry[0], *sorted((entry[1], entry[2]))) not in allowed
    ]
    return learning
