"""Semantic recovery."""

from __future__ import annotations

import numpy as np

from dedup_engine.config.matching import (
    JINA_MARGIN,
    JINA_THRESHOLD,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.learning.value_similarity import (
    ensure_context_embeddings,
    format_context,
    is_text_value,
)
from dedup_engine.matching.semantic_values import cosine


def recover_semantic(ctx: JobContext, semantic_jobs, inferred_values, aliases, variant_contrasts):
    for pid, f, fragments, competitors, targets in semantic_jobs:
        if inferred_values[pid].get(f):
            continue
        if len(targets) < 2:
            continue
        fragment_matrix = np.stack([ctx.embedding_cache[x] for x in fragments])
        competitor_matrix = np.stack([ctx.embedding_cache[x] for x in competitors])
        similarities = fragment_matrix @ competitor_matrix.T
        ranked = []
        for col, value in enumerate(competitors):
            row = int(similarities[:, col].argmax())
            ranked.append((float(similarities[row, col]), value, fragments[row]))
        ranked.sort(key=lambda x: (-x[0], x[1], x[2]))
        # Restrict alternatives to the observed
        # values of the current product family.
        family_ranked = [item for item in ranked if item[1] in targets]
        if len(family_ranked) < 2:
            continue
        best_score, best_value, fragment = family_ranked[0]
        best_alias = aliases.get((f, best_value), best_value)
        distinct_alternatives = []
        for score, value, other_fragment in family_ranked[1:]:
            other_alias = aliases.get((f, value), value)
            contrast = tuple(sorted((best_value, value))) in variant_contrasts[f]
            if best_alias == other_alias and not contrast:
                continue
            distinct_alternatives.append(score)
        if not distinct_alternatives:
            continue
        second_score = max(distinct_alternatives)
        gap = best_score - second_score
        # Preserve strong competing evidence
        # from outside the known product family.
        global_score, global_value, _ = ranked[0]
        global_alias = aliases.get((f, global_value), global_value)
        global_conflict = (
            global_value not in targets
            and global_alias != best_alias
            and global_score - best_score >= JINA_MARGIN
        )
        if best_score < JINA_THRESHOLD or gap < JINA_MARGIN or global_conflict:
            ctx.compound_audit["title_unresolved"][(pid, f)] = (fragment, best_value, best_score, gap)
            continue
        inferred_values[pid][f].add(best_value)
        ctx.compound_audit["title_recovery"][(pid, f)] = (fragment, best_value, best_score, gap)


def recover_context(ctx: JobContext, semantic_jobs, inferred_values, aliases, variant_contrasts):
    # Run the complete original V3 implementation.
    recover_semantic(ctx, semantic_jobs, inferred_values, aliases, variant_contrasts)
    pending = []
    required_texts = set()
    for pid, f, fragments, competitors, targets in semantic_jobs:
        # Contextual embeddings are fallback only.
        if inferred_values[pid].get(f):
            continue
        fragments = sorted({fragment for fragment in fragments if is_text_value(fragment)})
        competitors = sorted({value for value in competitors if isinstance(value, str)})
        if not fragments or len(competitors) < 2:
            continue
        pending.append((pid, f, fragments, competitors, set(targets)))
        required_texts.update(format_context(f, value) for value in fragments + competitors)
    ensure_context_embeddings(ctx, required_texts)
    for pid, f, fragments, competitors, targets in pending:
        fragment_matrix = np.stack(
            [ctx.context_embeddings[format_context(f, fragment)] for fragment in fragments]
        )
        competitor_matrix = np.stack(
            [ctx.context_embeddings[format_context(f, value)] for value in competitors]
        )
        similarities = fragment_matrix @ competitor_matrix.T
        ranked = []
        for col, value in enumerate(competitors):
            row = int(similarities[:, col].argmax())
            ranked.append((float(similarities[row, col]), value, fragments[row]))
        ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
        best_score, best_value, fragment = ranked[0]
        # Do not infer numeric variants using
        # contextual text similarity.
        if not is_text_value(best_value):
            ctx.similarity_audit["title_rejected"]["numeric_or_identifier"] += 1
            continue
        if best_value not in targets:
            ctx.similarity_audit["title_rejected"]["outside_product_family"] += 1
            continue
        best_alias = aliases.get((f, best_value), best_value)
        alternative_scores = []
        for score, value, _ in ranked[1:]:
            other_alias = aliases.get((f, value), value)
            contrast = tuple(sorted((best_value, value))) in variant_contrasts.get(f, set())
            if best_alias == other_alias and not contrast:
                continue
            alternative_scores.append(score)
        if not alternative_scores:
            continue
        gap = best_score - max(alternative_scores)
        if best_score < JINA_THRESHOLD:
            ctx.similarity_audit["title_rejected"]["below_threshold"] += 1
            continue
        if gap < JINA_MARGIN:
            ctx.similarity_audit["title_rejected"]["insufficient_margin"] += 1
            continue
        # Do not override a strong and distinct
        # original semantic alternative.
        raw_ranked = sorted(
            [
                (max(cosine(ctx, fragment, value) for fragment in fragments), value)
                for value in competitors
            ],
            key=lambda item: (-item[0], item[1]),
        )
        raw_best_score, raw_best_value = raw_ranked[0]
        raw_alias = aliases.get((f, raw_best_value), raw_best_value)
        raw_selected_score = max(cosine(ctx, x, best_value) for x in fragments)
        if (
            raw_alias != best_alias
            and raw_best_score >= JINA_THRESHOLD
            and raw_best_score - raw_selected_score >= JINA_MARGIN
        ):
            ctx.similarity_audit["title_rejected"]["strong_original_alternative"] += 1
            continue
        inferred_values[pid][f].add(best_value)
        ctx.similarity_audit["title_recovered"][(pid, f)] = (
            fragment,
            best_value,
            cosine(ctx, fragment, best_value),
            best_score,
            gap,
        )
