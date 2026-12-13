"""Catalog preparation."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import partial
from itertools import combinations

import numpy as np

from dedup_engine.config.global_config import (
    BRAND_SPEC_KEYS,
    INVALID_BRAND_VALUES,
    MODEL_SPEC_KEYS,
)
from dedup_engine.config.matching import (
    BARE_RE,
    COSINE_BATCH,
    JINA_THRESHOLD,
    MULTI_MIN_PRODUCTS,
    MULTI_MIN_RATIO,
    NAME_FALLBACK_THRESHOLD,
    NAME_MIN_SHARED_VALUES,
    NAME_MIN_VALUE_OVERLAP,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.learning.filter_mapping import (
    apply_filter_plan,
    correct_mapped_records,
)
from dedup_engine.learning.name_compatibility import dominant_type, type_compatible
from dedup_engine.learning.value_variants import learn_dynamic_value_variants
from dedup_engine.matching.identifier_contrast import extended_safe_value_pair
from dedup_engine.matching.semantic_values import cosine, ensure_embeddings
from dedup_engine.normalization import is_missing, text_hygiene
from dedup_engine.normalization.specification_values import (
    adaptive_split,
    context_normalize,
    filter_unit,
    value_type,
)
from dedup_engine.storage.specifications import parse_specs


def prepare_catalog(ctx: JobContext):
    ctx.records = [record.copy() for record in ctx.source_records]
    ctx.name_map = ctx.source_names.copy()
    ctx.name_members = defaultdict(set, {f: set(names) for f, names in ctx.source_members.items()})
    apply_filter_plan(ctx)
    for r in ctx.records:
        f = (r["cat"], ctx.name_map[r["cat"], r["name"]])
        r["filter"] = f
        hints = {filter_unit(name) for name in ctx.name_members[f] if filter_unit(name)}
        if (
            r["name"] not in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS
            and not r["boolean"]
            and BARE_RE.fullmatch(r["value"])
            and (len(hints) == 1)
        ):
            r["value"], _ = context_normalize(r["value"], next(iter(hints)))
    correct_mapped_records(ctx)
    ensure_embeddings(ctx, {r["value"] for r in ctx.records if not r["boolean"]})
    ctx.values_by_filter = defaultdict(set)
    ctx.value_presence = defaultdict(set)
    ctx.value_stores = defaultdict(Counter)
    for r in ctx.records:
        if r["boolean"]:
            continue
        f = r["filter"]
        value = r["value"]
        ctx.values_by_filter[f].add(value)
        ctx.value_presence[f, value].add(r["pid"])
    for (f, value), ids in ctx.value_presence.items():
        ctx.value_stores[f, value] = Counter((ctx.stores[pid] for pid in ids))
    ctx.value_edges = defaultdict(list)
    ctx.value_direct_scores = defaultdict(dict)
    for f, values in ctx.values_by_filter.items():
        keys = sorted(values)
        matrix = np.stack([ctx.embedding_cache[v] for v in keys])
        for i in range(0, len(keys), COSINE_BATCH):
            block_a = matrix[i : i + COSINE_BATCH]
            for j in range(i, len(keys), COSINE_BATCH):
                block_b = matrix[j : j + COSINE_BATCH]
                scores = block_a @ block_b.T
                valid = scores >= JINA_THRESHOLD
                if i == j:
                    valid = np.triu(valid, k=1)
                rows, cols = np.where(valid)
                for row, col in zip(rows, cols):
                    a = keys[i + row]
                    b = keys[j + col]
                    score = float(scores[row, col])
                    key = tuple(sorted((a, b)))
                    ctx.value_direct_scores[f][key] = score
                    ctx.value_edges[f].append((score, a, b))
        ctx.value_edges[f].sort(key=lambda e: (-e[0], e[1], e[2]))
    ctx.value_variant_learning = learn_dynamic_value_variants(ctx)
    from dedup_engine.matching.equivalence_gate import make_value_guard

    ctx.safe_value_pair = make_value_guard(
        partial(extended_safe_value_pair, ctx),
        mode=ctx.options.value_equivalence_mode,
        value_type=value_type,
        allowed_pairs=ctx.value_variant_learning["allowed_pairs"],
    )
    # Always wrap the original kernel, even on a repeated initialization.
    ctx.filter_presence = defaultdict(set)
    ctx.list_presence = defaultdict(set)
    ctx.mixed_presence = defaultdict(set)
    ctx.record_types = defaultdict(set)
    for r in ctx.records:
        f = r["filter"]
        pid = r["pid"]
        ctx.filter_presence[f].add(pid)
        if r["is_list"]:
            ctx.list_presence[f].add(pid)
            if not r["boolean"]:
                ctx.record_types[f, pid].add(value_type(r["value"]))
    for (f, pid), kinds in ctx.record_types.items():
        if len(kinds) >= 2:
            ctx.mixed_presence[f].add(pid)
    ctx.multi_filters = set()
    for f, ids in ctx.filter_presence.items():
        listed = len(ctx.list_presence[f])
        mixed = len(ctx.mixed_presence[f])
        if listed >= MULTI_MIN_PRODUCTS and listed / len(ids) >= MULTI_MIN_RATIO:
            ctx.multi_filters.add(f)
        elif mixed >= MULTI_MIN_PRODUCTS:
            ctx.multi_filters.add(f)


def initialize_catalog(ctx: JobContext):
    ctx.offer_count = len(ctx.products)
    ctx.stores = {i: str(p["store_id"]) for i, p in enumerate(ctx.products)}
    ctx.categories = {i: p["category_id"] for i, p in enumerate(ctx.products)}
    ctx.category_products = defaultdict(set)
    for pid, cat in ctx.categories.items():
        ctx.category_products[cat].add(pid)
    ctx.records = []
    parse_errors = []
    for pid, product in enumerate(ctx.products):
        cat = ctx.categories[pid]
        try:
            specs = parse_specs(product.get("specifications"))
        except Exception as exc:
            parse_errors.append((pid, str(exc)))
            continue
        for raw_name, raw_value in specs:
            if is_missing(raw_name) or is_missing(raw_value):
                continue
            name = text_hygiene(raw_name)
            if name in BRAND_SPEC_KEYS and text_hygiene(raw_value) in INVALID_BRAND_VALUES:
                continue
            values, is_list = (
                ([(text_hygiene(raw_value), False)], False)
                if name in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS
                else adaptive_split(raw_value, filter_unit(name))
            )
            for value, boolean in values:
                ctx.records.append(
                    {
                        "pid": pid,
                        "cat": cat,
                        "name": name,
                        "value": value,
                        "boolean": boolean,
                        "is_list": is_list,
                        "raw_name": raw_name,
                        "raw_value": raw_value,
                    }
                )
    assert ctx.records
    assert not parse_errors, parse_errors
    ensure_embeddings(ctx, {r["name"] for r in ctx.records})
    ctx.name_presence = defaultdict(set)
    ctx.name_list_presence = defaultdict(set)
    ctx.name_values = defaultdict(set)
    ctx.name_profiles = defaultdict(Counter)
    ctx.names_by_cat = defaultdict(set)
    for r in ctx.records:
        f = (r["cat"], r["name"])
        ctx.names_by_cat[r["cat"]].add(r["name"])
        ctx.name_presence[f].add(r["pid"])
        if r["is_list"]:
            ctx.name_list_presence[f].add(r["pid"])
        if not r["boolean"]:
            ctx.name_values[f].add(r["value"])
            ctx.name_profiles[f][value_type(r["value"])] += 1
        else:
            ctx.name_profiles[f]["boolean"] += 1
    ctx.name_map = {}
    ctx.name_members = defaultdict(set)
    for cat, names in ctx.names_by_cat.items():
        groups = {name: {name} for name in names}
        owner = {name: name for name in names}
        edges = []
        for a, b in combinations(sorted(names), 2):
            f1 = (cat, a)
            f2 = (cat, b)
            score = cosine(ctx, a, b)
            va = ctx.name_values[f1]
            vb = ctx.name_values[f2]
            shared = va & vb
            overlap = len(shared) / min(len(va), len(vb)) if va and vb else 0.0
            unit_a = dominant_type(ctx, f1)
            unit_b = dominant_type(ctx, f2)
            distribution_match = (
                score >= NAME_FALLBACK_THRESHOLD
                and len(shared) >= NAME_MIN_SHARED_VALUES
                and (overlap >= NAME_MIN_VALUE_OVERLAP)
                and (unit_a is not None)
                and (unit_a == unit_b)
                and unit_a.startswith("unit:")
                and (len(ctx.name_list_presence[f1]) / len(ctx.name_presence[f1]) < 0.05)
                and (len(ctx.name_list_presence[f2]) / len(ctx.name_presence[f2]) < 0.05)
            )
            if score >= JINA_THRESHOLD or distribution_match:
                edges.append((score, a, b, distribution_match))
        edges.sort(key=lambda e: (-e[0], e[1], e[2]))
        for score, a, b, distribution in edges:
            ra, rb = (owner[a], owner[b])
            if ra == rb:
                continue
            reason = None
            for x in groups[ra]:
                for y in groups[rb]:
                    if ctx.name_presence[cat, x] & ctx.name_presence[cat, y]:
                        reason = "cooccurrence"
                        break
                    if not type_compatible(ctx, (cat, x), (cat, y)):
                        reason = "incompatible_value_types"
                        break
                if reason:
                    break
            if reason:
                continue
            groups[ra].update(groups.pop(rb))
            for name in groups[ra]:
                owner[name] = ra
        for members in groups.values():
            representative = min(members, key=lambda name: (-len(ctx.name_presence[cat, name]), name))
            for name in members:
                ctx.name_map[cat, name] = representative
                ctx.name_members[cat, representative].add(name)
    ctx.source_records = tuple(ctx.records)
    ctx.source_names = dict(ctx.name_map)
    ctx.source_members = {f: frozenset(names) for f, names in ctx.name_members.items()}
