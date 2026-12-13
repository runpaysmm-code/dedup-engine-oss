"""Value similarity."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from dedup_engine.config.matching import JINA_MARGIN, JINA_THRESHOLD
from dedup_engine.core.job_context import JobContext
from dedup_engine.matching.embeddings import (
    ensure_embeddings,
)
from dedup_engine.matching.identifier_contrast import shared_store_contrast
from dedup_engine.matching.semantic_values import cosine
from dedup_engine.normalization.specification_values import (
    dynamic_signature,
    value_type,
)


def format_context(f, value):
    return f"{f[1]}: {value}"


def ensure_context_embeddings(ctx: JobContext, texts):
    return ensure_embeddings(
        texts, ctx.model, ctx.context_embeddings, contextual_audit=ctx.similarity_audit
    )


def is_text_value(value):
    return isinstance(value, str) and value_type(value) == "text" and not dynamic_signature(value)


def prepare_value_edges(ctx: JobContext):
    jobs = {}
    required_texts = set()
    for f, values in ctx.values_by_filter.items():
        text_values = sorted({value for value in values if is_text_value(value)})
        if len(text_values) < 2:
            continue
        # Preserve original high-scoring proposals.
        original_candidates = set()
        for score, a, b in ctx.value_edges.get(f, []):
            if score >= JINA_THRESHOLD:
                original_candidates.add(a)
                original_candidates.add(b)
        unresolved = set(text_values) - original_candidates
        if len(unresolved) < 2:
            continue
        jobs[f] = (text_values, unresolved)
        required_texts.update(format_context(f, value) for value in text_values)
    ensure_context_embeddings(ctx, required_texts)
    extra_edges = defaultdict(list)
    for f, (values, unresolved) in jobs.items():
        matrix = np.stack([ctx.context_embeddings[format_context(f, value)] for value in values])
        similarities = matrix @ matrix.T
        np.fill_diagonal(similarities, -np.inf)
        best_candidates = {}
        # Rank against all observed text alternatives,
        # including alternatives that cannot be merged.
        for i, value in enumerate(values):
            if value not in unresolved:
                continue
            ranked = np.argsort(-similarities[i], kind="stable")
            j = int(ranked[0])
            score = float(similarities[i, j])
            second = float(similarities[i, ranked[1]]) if len(values) > 2 else -1.0
            gap = score - second
            if score >= JINA_THRESHOLD and gap >= JINA_MARGIN:
                best_candidates[value] = (values[j], score, gap)
        # Require mutual best matches and preserve
        # the original store-level contrast rules.
        for a, (b, score, gap_a) in best_candidates.items():
            if a >= b:
                continue
            if b not in best_candidates:
                continue
            reverse, reverse_score, gap_b = best_candidates[b]
            if reverse != a:
                continue
            stores_a = ctx.value_stores.get((f, a), set())
            stores_b = ctx.value_stores.get((f, b), set())
            if not stores_a or not stores_b:
                continue
            if stores_a & stores_b:
                continue
            if shared_store_contrast(ctx, f, a, b):
                continue
            raw_score = cosine(ctx, a, b)
            if raw_score >= JINA_THRESHOLD:
                continue
            contextual_score = min(score, reverse_score)
            extra_edges[f].append((contextual_score, a, b))
            ctx.similarity_audit["value_proposals"][(f, a, b)] = (
                raw_score,
                contextual_score,
                min(gap_a, gap_b),
            )
    return extra_edges


def group_values(ctx: JobContext, threshold):
    extra_edges = prepare_value_edges(ctx)
    aliases = {}
    blocked = 0
    accepted = 0
    for f, values in ctx.values_by_filter.items():
        owner = {v: v for v in values}
        groups = {v: {v} for v in values}
        edges = ctx.value_edges[f]
        if f in extra_edges:
            edges = sorted(edges + extra_edges[f], key=lambda item: (-item[0], item[1], item[2]))
        for score, a, b in edges:
            if score < threshold:
                continue
            ra, rb = (owner[a], owner[b])
            if ra == rb:
                continue
            valid = all(
                (
                    ctx.safe_value_pair(f, x, y)
                    and ctx.value_direct_scores[f].get(tuple(sorted((x, y))), 0) >= threshold
                    for x in groups[ra]
                    for y in groups[rb]
                )
            )
            if not valid:
                blocked += 1
                continue
            groups[ra].update(groups.pop(rb))
            for value in groups[ra]:
                owner[value] = ra
            accepted += 1
        for members in groups.values():
            representative = min(members, key=lambda value: (-len(ctx.value_presence[f, value]), value))
            for value in members:
                aliases[f, value] = representative
    return (aliases, accepted, blocked)
