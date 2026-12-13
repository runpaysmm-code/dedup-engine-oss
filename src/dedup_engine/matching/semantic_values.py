"""Semantic values."""

from __future__ import annotations

from dedup_engine.core.job_context import JobContext
from dedup_engine.matching.embeddings import ensure_embeddings as _ensure_embeddings
from dedup_engine.matching.embeddings import seed_embeddings as _seed_embeddings
from dedup_engine.matching.guards import (
    baseline_safe_value_pair as _baseline_safe_value_pair,
)
from dedup_engine.matching.scoring import cosine as _matching_cosine
from dedup_engine.normalization.specification_values import (
    dynamic_signature,
    identifier_key,
    value_type,
)


def seed_embeddings(ctx: JobContext):
    ctx.embedding_cache = _seed_embeddings(ctx.products, ctx.model)


def ensure_embeddings(ctx: JobContext, texts):
    return _ensure_embeddings(texts, ctx.model, ctx.embedding_cache)


def cosine(ctx: JobContext, a, b):
    return _matching_cosine(a, b, ctx.embedding_cache)


def baseline_safe_value_pair(ctx: JobContext, f, a, b):
    if a == b:
        return True
    return _baseline_safe_value_pair(
        f, a, b, value_type, dynamic_signature, identifier_key, ctx.value_stores, ctx.value_presence
    )
