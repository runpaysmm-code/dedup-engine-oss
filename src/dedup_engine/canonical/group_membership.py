"""Group membership."""

from __future__ import annotations

from itertools import combinations


def group_pairs(result):
    return {pair for group in result["approved_groups"] for pair in combinations(sorted(group), 2)}


def value_set(value):
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return set(value)
