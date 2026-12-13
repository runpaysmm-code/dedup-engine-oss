"""Lexical recovery."""

from __future__ import annotations

import numpy as np

from dedup_engine.config.matching import (
    JINA_MARGIN,
    JINA_THRESHOLD,
    V5_GLOBAL_TOLERANCE,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.extraction.segmentation import (
    build_lexicon,
    compact_tokens,
    lexical_tokens,
    split_known_word,
)
from dedup_engine.extraction.semantic_recovery import recover_context
from dedup_engine.learning.value_similarity import (
    ensure_context_embeddings,
    format_context,
    is_text_value,
)
from dedup_engine.matching.semantic_values import cosine


def same_value(f, a, b, aliases, contrasts):
    if a == b:
        return True
    if tuple(sorted((a, b))) in contrasts.get(f, set()):
        return False
    return aliases.get((f, a), a) == aliases.get((f, b), b)


def exact_compound(f, fragments, competitors, targets, aliases, contrasts):
    candidates = []
    for fragment in fragments:
        compact = compact_tokens(fragment)
        if len(compact) < 6:
            continue
        if not compact.isalpha():
            continue
        for value in competitors:
            if fragment == value:
                continue
            if not is_text_value(value):
                continue
            if compact_tokens(value) != compact:
                continue
            if lexical_tokens(fragment) == lexical_tokens(value):
                continue
            candidates.append((value, fragment))
    if not candidates:
        return None
    best_value, fragment = sorted(candidates)[0]
    if best_value not in targets:
        return None
    # Require a unique normalized identity.
    if any(not same_value(f, best_value, value, aliases, contrasts) for value, _ in candidates):
        return None
    return best_value, fragment


def recover_lexical(ctx: JobContext, semantic_jobs, inferred_values, aliases, variant_contrasts):
    # Keep all original V3 and V4 recoveries.
    recover_context(ctx, semantic_jobs, inferred_values, aliases, variant_contrasts)
    lexicon = build_lexicon(ctx)
    pending = []
    required_texts = set()
    for pid, f, fragments, competitors, targets in semantic_jobs:
        if inferred_values[pid].get(f):
            continue
        original_fragments = sorted({value for value in fragments if is_text_value(value)})
        competitors = sorted({value for value in competitors if isinstance(value, str)})
        targets = set(targets)
        if not original_fragments:
            continue
        if len(competitors) < 2:
            continue
        compound = exact_compound(
            f, original_fragments, competitors, targets, aliases, variant_contrasts
        )
        if compound:
            value, fragment = compound
            inferred_values[pid][f].add(value)
            ctx.hierarchy_audit["compound_recovery"][(pid, f)] = (
                fragment,
                value,
                "exact_compact_identity",
            )
            continue
        expanded = set(original_fragments)
        for fragment in original_fragments:
            expanded.update(split_known_word(fragment, lexicon))
        expanded = sorted(expanded)
        pending.append((pid, f, original_fragments, expanded, competitors, targets))
        required_texts.update(format_context(f, value) for value in expanded + competitors)
    ensure_context_embeddings(ctx, required_texts)
    for pid, f, original_fragments, expanded, competitors, targets in pending:
        fragment_matrix = np.stack(
            [ctx.context_embeddings[format_context(f, value)] for value in expanded]
        )
        competitor_matrix = np.stack(
            [ctx.context_embeddings[format_context(f, value)] for value in competitors]
        )
        similarities = fragment_matrix @ competitor_matrix.T
        ranked = []
        for col, value in enumerate(competitors):
            row = int(similarities[:, col].argmax())
            ranked.append((float(similarities[row, col]), value, expanded[row]))
        ranked.sort(key=lambda x: (-x[0], x[1], x[2]))
        family_ranked = [item for item in ranked if item[1] in targets]
        if len(family_ranked) < 2:
            continue
        score, value, fragment = family_ranked[0]
        if not is_text_value(value):
            continue
        alternatives = [
            s
            for s, other, _ in family_ranked[1:]
            if not same_value(f, value, other, aliases, variant_contrasts)
        ]
        if not alternatives:
            continue
        gap = score - max(alternatives)
        if score < JINA_THRESHOLD:
            ctx.hierarchy_audit["rejected"]["family_below_threshold"] += 1
            continue
        if gap < JINA_MARGIN:
            ctx.hierarchy_audit["rejected"]["family_insufficient_margin"] += 1
            continue
        global_score, global_value, _ = ranked[0]
        global_same = same_value(f, value, global_value, aliases, variant_contrasts)
        if not global_same and global_score - score > V5_GLOBAL_TOLERANCE:
            ctx.hierarchy_audit["rejected"]["strong_global_alternative"] += 1
            continue
        # Preserve strong original semantic evidence.
        raw_ranked = sorted(
            [
                (max(cosine(ctx, part, candidate) for part in original_fragments), candidate)
                for candidate in competitors
            ],
            key=lambda x: (-x[0], x[1]),
        )
        raw_best_score, raw_best = raw_ranked[0]
        raw_selected = max(cosine(ctx, part, value) for part in original_fragments)
        if (
            not same_value(f, raw_best, value, aliases, variant_contrasts)
            and raw_best_score >= JINA_THRESHOLD
            and raw_best_score - raw_selected >= JINA_MARGIN
        ):
            ctx.hierarchy_audit["rejected"]["strong_original_alternative"] += 1
            continue
        inferred_values[pid][f].add(value)
        ctx.hierarchy_audit["family_recovery"][(pid, f)] = (
            fragment,
            value,
            raw_selected,
            score,
            gap,
            global_value,
            global_score,
        )
        if fragment not in original_fragments:
            ctx.hierarchy_audit["compound_recovery"][(pid, f)] = (
                fragment,
                value,
                "segmented_contextual_match",
            )


def contains_phrase(ctx: JobContext, pid, value):
    title = lexical_tokens(ctx.products[pid].get("title") or "")
    phrase = lexical_tokens(value)
    if not phrase:
        return False
    length = len(phrase)
    return any(title[i : i + length] == phrase for i in range(len(title) - length + 1))
