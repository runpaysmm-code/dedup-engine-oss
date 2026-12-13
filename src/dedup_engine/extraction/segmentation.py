"""Segmentation."""

from __future__ import annotations

from dedup_engine.core.job_context import JobContext
from dedup_engine.extraction.tokenization import tokens
from dedup_engine.learning.hierarchical_values import word_splits
from dedup_engine.normalization import text_hygiene


def lexical_tokens(value):
    return tuple(tokens(value.lower()))


def compact_tokens(value):
    return "".join(lexical_tokens(value))


def build_lexicon(ctx: JobContext):
    lexicon = set()
    for p in ctx.products:
        lexicon.update(t for t in lexical_tokens(p.get("title") or "") if len(t) >= 3 and t.isalpha())
    for values in ctx.values_by_filter.values():
        for value in values:
            if isinstance(value, str):
                lexicon.update(t for t in lexical_tokens(value) if len(t) >= 3 and t.isalpha())
    return lexicon


def split_known_word(value, lexicon):
    parts = lexical_tokens(value)
    if len(parts) != 1:
        return set()
    word = parts[0]
    if len(word) < 6 or not word.isalpha():
        return set()
    candidates = {f"{a} {b}" for a, b in word_splits(word) if a in lexicon and b in lexicon}
    # Avoid excessive segmentation ambiguity.
    if len(candidates) > 4:
        return set()
    return candidates


def normalized_tokens(value):
    return tuple(lexical_tokens(text_hygiene(value)))


def contains_tokens(title, phrase):
    if not phrase:
        return False
    return any(title[i : i + len(phrase)] == phrase for i in range(len(title) - len(phrase) + 1))


def split_supported_word(word, vocabulary):
    if not word.isalpha() or len(word) < 6:
        return []
    options = {(a, b) for a, b in word_splits(word) if a in vocabulary or b in vocabulary}
    # Prefer fully observed segmentations.
    # Partial segmentations remain candidates only.
    complete = {option for option in options if all(token in vocabulary for token in option)}
    return sorted(complete or options)


def segment_fragment(ctx: JobContext, f, fragment):
    state = ctx.variant_state
    vocabulary = state["vocabulary"][f[0]]
    tokens = value_tokens(fragment)
    options = set()
    for i, token in enumerate(tokens):
        for parts in split_supported_word(token, vocabulary):
            segmented = tokens[:i] + parts + tokens[i + 1 :]
            options.add(" ".join(segmented))
    original = " ".join(tokens)
    options.discard(original)
    # Avoid unbounded combinatorial expansion.
    if len(options) > 8:
        return []
    return sorted(options)


def value_tokens(value):
    return tuple(normalized_tokens(str(value)))
