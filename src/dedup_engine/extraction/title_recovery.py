"""Title recovery."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from dedup_engine.config.matching import (
    JINA_MARGIN,
    JINA_THRESHOLD,
    V6_COMMON_TOKEN_RATIO,
    V6_GLOBAL_TOLERANCE,
    V6_MIN_TOKEN_DOCUMENTS,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_title_event, reject
from dedup_engine.extraction.lexical_recovery import (
    contains_phrase,
    recover_lexical,
    same_value,
)
from dedup_engine.extraction.segmentation import (
    build_lexicon,
    lexical_tokens,
    split_known_word,
)
from dedup_engine.extraction.title_prefixes import clean_fragments, clean_with_prefixes
from dedup_engine.learning.value_similarity import (
    ensure_context_embeddings,
    format_context,
    is_text_value,
)
from dedup_engine.matching.semantic_values import cosine
from dedup_engine.normalization import text_hygiene


def prepare_title_profiles(ctx: JobContext, semantic_jobs):
    documents = {}
    for pid, product_data in enumerate(ctx.products):
        normalized = (text_hygiene(product_data.get("title") or ""), False)[0]
        documents[pid] = set(lexical_tokens(normalized))
    # Include actual normalized fragments.
    for pid, f, fragments, competitors, targets in semantic_jobs:
        for fragment in fragments:
            documents[pid].update(lexical_tokens(fragment))
    store_documents = defaultdict(list)
    for pid, words in documents.items():
        key = (ctx.categories[pid], ctx.stores[pid])
        store_documents[key].append(words)
    store_common = {}
    for key, docs in store_documents.items():
        counts = Counter(word for document in docs for word in document)
        store_common[key] = {
            word
            for word, count in counts.items()
            if count >= V6_MIN_TOKEN_DOCUMENTS and count / len(docs) >= V6_COMMON_TOKEN_RATIO
        }
    return documents, store_common


def distinct_gap(ranked, best_value, best_score, f, aliases, contrasts):
    alternatives = [
        score
        for score, value, fragment in ranked
        if not same_value(f, value, best_value, aliases, contrasts)
    ]
    if not alternatives:
        return None
    return best_score - max(alternatives)


def rank_title(ctx: JobContext, f, fragments, candidates):
    texts = {format_context(f, value) for value in fragments + candidates}
    ensure_context_embeddings(ctx, texts)
    fm = np.stack([ctx.context_embeddings[format_context(f, value)] for value in fragments])
    cm = np.stack([ctx.context_embeddings[format_context(f, value)] for value in candidates])
    similarities = fm @ cm.T
    ranked = []
    for col, value in enumerate(candidates):
        row = int(similarities[:, col].argmax())
        ranked.append((float(similarities[row, col]), value, fragments[row]))
    return sorted(ranked, key=lambda item: (-item[0], item[1], item[2]))


def title_recovery(
    ctx: JobContext, semantic_jobs, inferred_values, aliases, variant_contrasts, families, raw_values
):
    clean_title = clean_fragments if ctx.discover else clean_with_prefixes
    semantic_jobs = list(semantic_jobs)
    if ctx.options.trace_titles:
        ctx.title_jobs.update((pid, f) for pid, f, fragments, competitors, targets in semantic_jobs)
    # Preserve all accepted V3/V4/V5 recoveries.
    recover_lexical(ctx, semantic_jobs, inferred_values, aliases, variant_contrasts)
    family_members = defaultdict(set)
    for pid, entries in families.items():
        for family in entries:
            family_members[family].add(pid)
    documents, store_common = prepare_title_profiles(ctx, semantic_jobs)
    lexicon = build_lexicon(ctx)
    for pid, f, fragments, competitors, targets in semantic_jobs:
        if inferred_values[pid].get(f):
            continue
        candidates = sorted({value for value in competitors if isinstance(value, str)})
        targets = set(targets)
        clean = clean_title(
            ctx,
            pid,
            f,
            fragments,
            targets,
            documents,
            store_common,
            families,
            family_members,
            raw_values,
        )
        if not clean or len(candidates) < 2:
            reject(ctx, "no_discriminative_fragments", pid=pid, filter=f)
            continue
        expanded = set(clean)
        for fragment in clean:
            splits = split_known_word(fragment, lexicon)
            expanded.update(splits)
            if splits:
                record_title_event(
                    ctx,
                    "COMPOUND SEGMENTATION",
                    pid=pid,
                    filter=f,
                    original=fragment,
                    splits=sorted(splits),
                )
        expanded = sorted(expanded)
        ranked = rank_title(ctx, f, expanded, candidates)
        family_ranked = [item for item in ranked if item[1] in targets]
        global_score, global_value, global_fragment = ranked[0]
        global_gap = distinct_gap(ranked, global_value, global_score, f, aliases, variant_contrasts)
        if ctx.options.trace_titles:
            ctx.title_rankings[(pid, f)] = {
                "global": ranked[:8],
                "family": family_ranked,
                "global_gap": global_gap,
                "targets": targets,
                "fragments": expanded,
            }
        record_title_event(
            ctx,
            "SEMANTIC RANKING",
            pid=pid,
            filter=f,
            global_top=ranked[:8],
            family_top=family_ranked,
            global_gap=global_gap,
        )
        if len(family_ranked) < 2:
            reject(ctx, "insufficient_family_alternatives", pid=pid, filter=f)
            continue
        score, value, fragment = family_ranked[0]
        if not is_text_value(value):
            continue
        gap = distinct_gap(family_ranked, value, score, f, aliases, variant_contrasts)
        if score < JINA_THRESHOLD:
            reject(ctx, "below_threshold", pid=pid, filter=f, value=value, score=score)
            continue
        if gap is None or gap < JINA_MARGIN:
            reject(
                ctx, "insufficient_family_margin", pid=pid, filter=f, value=value, score=score, gap=gap
            )
            continue
        global_same = same_value(f, value, global_value, aliases, variant_contrasts)
        if not global_same:
            if global_score - score > V6_GLOBAL_TOLERANCE or contains_phrase(ctx, pid, global_value):
                reject(
                    ctx,
                    "strong_global_alternative",
                    pid=pid,
                    filter=f,
                    selected=value,
                    global_value=global_value,
                    global_score=global_score,
                    selected_score=score,
                )
                continue
        # ADAPTIVE ORIGINAL EMBEDDING GUARD
        raw_ranked = sorted(
            [
                (max(cosine(ctx, part, candidate) for part in clean), candidate)
                for candidate in candidates
            ],
            key=lambda item: (-item[0], item[1]),
        )
        raw_best_score, raw_best = raw_ranked[0]
        raw_selected = max(cosine(ctx, part, value) for part in clean)
        original_conflict = (
            not same_value(f, raw_best, value, aliases, variant_contrasts)
            and raw_best_score >= JINA_THRESHOLD
            and raw_best_score - raw_selected >= JINA_MARGIN
        )
        if original_conflict:
            # Keep the original guard when its
            # alternative exists in the same family
            # or has exact title evidence.
            original_is_local = any(
                same_value(f, raw_best, target, aliases, variant_contrasts) for target in targets
            )
            original_is_exact = contains_phrase(ctx, pid, raw_best)
            if original_is_local or original_is_exact:
                reject(
                    ctx,
                    "strong_original_local_alternative",
                    pid=pid,
                    filter=f,
                    raw_best=raw_best,
                    raw_score=raw_best_score,
                    selected=value,
                )
                continue
            record_title_event(
                ctx,
                "ADAPTIVE GUARD RELAXATION",
                pid=pid,
                filter=f,
                outside_family=raw_best,
                original_score=raw_best_score,
                selected=value,
                selected_score=score,
            )
        inferred_values[pid][f].add(value)
        record_title_event(
            ctx,
            "NEW TITLE RECOVERIES",
            pid=pid,
            filter=f,
            fragment=fragment,
            value=value,
            raw_score=raw_selected,
            contextual_score=score,
            gap=gap,
            global_value=global_value,
            global_score=global_score,
        )
