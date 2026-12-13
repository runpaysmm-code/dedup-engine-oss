"""Identifier contrast."""

from __future__ import annotations

import re

from dedup_engine.core.job_context import JobContext
from dedup_engine.matching.semantic_values import baseline_safe_value_pair
from dedup_engine.normalization.specification_values import (
    dynamic_signature,
    measurement,
    value_type,
)


def split_identifier_annotation(value):
    base = value
    annotations = []
    while True:
        match = re.search(r"\s*\(([^()]*)\)\s*$", base)
        if not match:
            break
        content = match.group(1).strip()
        measure = measurement(content)
        if measure is None:
            break
        number, unit = measure
        if unit is None:
            break
        remaining = base[: match.start()].strip()
        if not re.search(r"\d", remaining):
            break
        if not any(c.isalpha() for c in remaining):
            break
        annotations.append((unit, number))
        base = remaining
    return base, tuple(sorted(annotations))


def identifier_tokens(value):
    return tuple(re.findall(r"[^\W_]+", value))


def identifier_difference(a, b):
    base_a, ann_a = split_identifier_annotation(a)
    base_b, ann_b = split_identifier_annotation(b)
    sig_a = dynamic_signature(base_a)
    sig_b = dynamic_signature(base_b)
    # Primary numeric identifiers must agree.
    if not sig_a or sig_a != sig_b:
        return None
    ta = identifier_tokens(base_a)
    tb = identifier_tokens(base_b)
    # Preserve explicit conflicting annotations.
    if ann_a and ann_b and ann_a != ann_b:
        return None
    operations = []
    if ta == tb:
        core = ta
    else:
        short, long = sorted((ta, tb), key=lambda x: (len(x), x))
        if len(short) == len(long):
            return None
        positions = [i for i in range(len(long) - len(short) + 1) if long[i : i + len(short)] == short]
        if len(positions) != 1:
            return None
        i = positions[0]
        prefix = long[:i]
        suffix = long[i + len(short) :]
        # Never remove additional numeric identifiers.
        if any(re.search(r"\d", token) for token in prefix + suffix):
            return None
        if prefix:
            operations.append(("prefix", prefix))
        if suffix:
            operations.append(("suffix", suffix))
        core = short
    # Learn annotation types instead of
    # automatically stripping measurements.
    if ann_a != ann_b:
        annotations = ann_a or ann_b
        for unit, number in annotations:
            operations.append(("annotation", (unit,)))
    if not operations:
        return None
    return {"core": core, "numeric_core": sig_a, "operations": tuple(sorted(operations))}


def shared_store_contrast(ctx: JobContext, f, a, b):
    ids_a = ctx.value_presence[(f, a)]
    ids_b = ctx.value_presence[(f, b)]
    stores_a = {ctx.stores[pid] for pid in ids_a - ids_b}
    stores_b = {ctx.stores[pid] for pid in ids_b - ids_a}
    return bool(stores_a & stores_b)


def extended_safe_value_pair(ctx: JobContext, f, a, b):
    if a == b:
        return True
    # Preserve all previous protections.
    if baseline_safe_value_pair(ctx, f, a, b):
        return True
    if value_type(a) != "identifier" or value_type(b) != "identifier":
        return False
    key = (f, *sorted((a, b)))
    # Only allow exceptions supported by
    # patterns learned from the catalog.
    return key in ctx.value_variant_learning["allowed_pairs"]
