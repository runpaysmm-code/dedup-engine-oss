"""Existing semantic embedding operations; no new model calls or model initialization."""

import time

import numpy as np

from dedup_engine.config.global_config import (
    BRAND_SPEC_KEYS,
    INVALID_BRAND_VALUES,
    MODEL_SPEC_KEYS,
)
from dedup_engine.normalization import (
    is_missing,
    normalize_value,
    split_value,
    text_hygiene,
)
from dedup_engine.storage.specifications import parse_specs


def seed_embeddings(products, model):
    texts = set()
    for p in products:
        for name, raw in parse_specs(p):
            if (
                is_missing(name)
                or is_missing(raw)
                or (text_hygiene(name) in BRAND_SPEC_KEYS and text_hygiene(raw) in INVALID_BRAND_VALUES)
            ):
                continue
            for part in split_value(raw)[0]:
                if is_missing(part):
                    continue
                v, boolean = (
                    (text_hygiene(part), False)
                    if text_hygiene(name) in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS
                    else normalize_value(part)
                )
                texts.add(text_hygiene(name))
                if not boolean:
                    texts.add(v)
    texts = sorted(texts)
    assert texts, "No embedding texts found"
    vectors = model.encode_document(
        texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True
    ).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    assert np.isfinite(vectors).all() and np.all(norms > 0)
    vectors /= norms
    return dict(zip(texts, vectors))


def ensure_embeddings(texts, model, embedding_cache, *, contextual_audit=None):
    """Share batching, preserving the contextual path's zero-norm floor."""
    missing = sorted(set(texts) - embedding_cache.keys())
    if not missing:
        return 0
    started = time.perf_counter()
    vectors = np.asarray(
        model.encode_document(
            missing, batch_size=64, show_progress_bar=contextual_audit is None, convert_to_numpy=True
        ),
        dtype=np.float32,
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if contextual_audit is None:
        assert np.isfinite(vectors).all() and np.all(norms > 0)
    else:
        norms = np.maximum(norms, 1e-12)
    vectors /= norms
    embedding_cache.update(zip(missing, vectors))
    if contextual_audit is not None:
        contextual_audit["embedding_count"] += len(missing)
        contextual_audit["embedding_time"] += time.perf_counter() - started
    return len(missing)
