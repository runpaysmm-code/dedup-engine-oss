"""Cosine similarity for cached normalized vectors."""

import numpy as np


def cosine(a, b, embedding_cache):
    if a == b:
        return 1.0
    return float(np.dot(embedding_cache[a], embedding_cache[b]))
