"""Variant profiles."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event, trace
from dedup_engine.extraction.segmentation import normalized_tokens, value_tokens
from dedup_engine.learning.value_similarity import is_text_value


def title_tail(ctx: JobContext, pid, anchor):
    title = normalized_tokens(ctx.products[pid]["title"])
    positions = [i for i in range(len(title) - len(anchor) + 1) if title[i : i + len(anchor)] == anchor]
    if len(positions) != 1:
        return None
    suffix = title[positions[0] + len(anchor) :]
    numeric_positions = [i for i, token in enumerate(suffix) if re.search(r"\d", token)]
    if numeric_positions:
        tail = suffix[numeric_positions[-1] + 1 :]
    else:
        tail = suffix
    if not 1 <= len(tail) <= 4:
        return None
    if not all(token.isalpha() for token in tail):
        return None
    numeric_signature = tuple(token for token in suffix if re.search(r"\d", token))
    return {"fragment": " ".join(tail), "numeric_signature": numeric_signature, "anchor": anchor}


def learn_variants(ctx: JobContext, base, aliases):
    raw = base.raw_values
    signatures = ctx.evidence.get("model_signatures", {})
    variant_filters = set()
    for filters in base.family_variants.values():
        variant_filters.update(filters)

    def original(pid, f):
        return {aliases.get((f, value), value) for value in raw.get(pid, {}).get(f, set())}

    tails = {}
    siblings = defaultdict(list)
    global_values = defaultdict(set)
    family_values = defaultdict(set)
    learned_aliases = defaultdict(lambda: defaultdict(set))
    for pid, signature in signatures.items():
        if not signature["known"]:
            continue
        anchor = signature["anchor"]
        tail = title_tail(ctx, pid, anchor)
        if tail:
            tails[pid] = tail
            if tail["numeric_signature"]:
                siblings[
                    (ctx.categories[pid], ctx.stores[pid], anchor, tail["numeric_signature"])
                ].append(pid)
        for f in variant_filters:
            if f[0] != ctx.categories[pid]:
                continue
            values = original(pid, f)
            if len(values) != 1:
                continue
            value = next(iter(values))
            if not is_text_value(value):
                continue
            global_values[f].add(value)
            family_values[(f, anchor, ctx.stores[pid])].add(value)
    # Learn from preserved baseline pairs.
    # Only use filters actually matched in V8.
    for a, b in ctx.seed_pairs:
        matched_filters = ctx.seed_fields[a, b]
        for source, target in ((a, b), (b, a)):
            tail = tails.get(source)
            signature = signatures.get(target)
            if not tail or not signature:
                continue
            if not signature["known"]:
                continue
            if tail["anchor"] != (signature["anchor"]):
                continue
            for f in variant_filters & matched_filters:
                values = original(target, f)
                if len(values) != 1:
                    continue
                value = next(iter(values))
                if not is_text_value(value):
                    continue
                source_values = original(source, f)
                if source_values and source_values != {value}:
                    continue
                key = (f, tail["fragment"])
                learned_aliases[key][value].add(tail["anchor"])
    ctx.evidence["v10_variant"] = {
        "original": original,
        "filters": variant_filters,
        "tails": tails,
        "siblings": siblings,
        "global_values": global_values,
        "family_values": family_values,
        "learned_aliases": learned_aliases,
        "rank_cache": {},
    }
    for (f, fragment), mapping in learned_aliases.items():
        record_event(
            ctx,
            "V10 CROSS-FAMILY ALIAS",
            filter=f,
            fragment=fragment,
            mapping={value: sorted(families) for value, families in mapping.items()},
        )
    record_event(
        ctx,
        "V10 VARIANT LEARNING",
        filters=sorted(variant_filters),
        extracted_tails=len(tails),
        sibling_groups=len(siblings),
        learned_aliases=len(learned_aliases),
    )


def learn_variant_roles(ctx: JobContext, base, aliases):
    learn_variants(ctx, base, aliases)
    if not ctx.stage["token"]:
        return
    data = ctx.evidence["v10_variant"]
    signatures = ctx.evidence.get("model_signatures", {})
    original = data["original"]
    token_evidence = defaultdict(lambda: defaultdict(set))
    expressions = defaultdict(lambda: defaultdict(set))
    learned_hierarchies = set()
    for key in ctx.hierarchy_audit["hierarchy_patterns"]:
        if not (isinstance(key, tuple) and len(key) == 2):
            continue
        detailed_f, general_f = key
        if not (detailed_f in data["filters"] and general_f in data["filters"]):
            continue
        learned_hierarchies.add((detailed_f, general_f))
    # Learn tokens from original paired attributes,
    # not from manually supplied color names.
    for pid, signature in signatures.items():
        if not signature["known"]:
            continue
        family = signature["anchor"]
        for detailed_f, general_f in learned_hierarchies:
            if detailed_f[0] != ctx.categories[pid]:
                continue
            detailed = original(pid, detailed_f)
            general = original(pid, general_f)
            if len(detailed) != 1 or len(general) != 1:
                continue
            detail = next(iter(detailed))
            value = next(iter(general))
            if not (is_text_value(detail) and is_text_value(value)):
                continue
            tokens = normalized_tokens(detail)
            if not tokens:
                continue
            for token in set(tokens):
                if len(token) < 2 or not token.isalpha():
                    continue
                key = (general_f, token)
                token_evidence[key][value].add((family, detail))
                expressions[key][value].add(detail)
    data["v12_token_evidence"] = token_evidence
    data["v12_token_expressions"] = expressions
    record_event(
        ctx, "V12 TOKEN LEARNING", hierarchies=sorted(learned_hierarchies), tokens=len(token_evidence)
    )
    for (f, token), mapping in token_evidence.items():
        record_event(
            ctx,
            "V12 TOKEN PROFILE",
            filter=f,
            token=token,
            mapping={value: sorted(evidence) for value, evidence in mapping.items()},
        )


def learn_variant_hierarchy(ctx: JobContext, base, aliases):
    result = learn_variant_roles(ctx, base, aliases)
    original = ctx.evidence.get("v10_variant", {})
    signatures = ctx.evidence.get("model_signatures", {})
    raw = defaultdict(lambda: defaultdict(set))
    vocabulary = defaultdict(Counter)
    family_values = defaultdict(set)
    value_families = defaultdict(set)
    hierarchy = defaultdict(lambda: defaultdict(set))
    token_evidence = defaultdict(lambda: defaultdict(set))
    variant_filters = set(original.get("filters", []))
    relations = set()
    for key in ctx.hierarchy_audit.get("hierarchy_patterns", {}):
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(f, tuple) and len(f) == 2 for f in key)
        ):
            detail, general = key
            if detail[0] == general[0]:
                relations.add((detail, general))
                variant_filters.update((detail, general))
    for record in ctx.records:
        if record["boolean"]:
            continue
        pid = record["pid"]
        f = record["filter"]
        value = record["value"]
        raw[pid][f].add(value)
        if f not in variant_filters:
            continue
        for token in value_tokens(value):
            if token.isalpha() and len(token) >= 3:
                vocabulary[f[0]][token] += 1
        signature = signatures.get(pid, {})
        if not signature.get("known"):
            continue
        family = signature["anchor"]
        family_values[(f, family)].add(value)
        value_families[(f, value)].add(family)
    # Learn additional words from title fragments.
    # No category-specific vocabulary.
    for pid, tail in original.get("tails", {}).items():
        for token in value_tokens(tail.get("fragment", "")):
            if token.isalpha() and len(token) >= 3:
                vocabulary[ctx.categories[pid]][token] += 1
    # Learn directional detail -> general relations
    # exclusively from original attributes.
    for pid, attrs in raw.items():
        signature = signatures.get(pid, {})
        if not signature.get("known"):
            continue
        family = signature["anchor"]
        for detail, general in relations:
            details = attrs.get(detail, set())
            generals = attrs.get(general, set())
            if len(details) != 1 or len(generals) != 1:
                continue
            d = next(iter(details))
            g = next(iter(generals))
            if not (isinstance(d, str) and isinstance(g, str)):
                continue
            if not all(token.isalpha() for token in (value_tokens(d) + value_tokens(g))):
                continue
            hierarchy[(detail, general, d)][g].add((family, pid))
            for token in set(value_tokens(d)):
                if len(token) >= 3:
                    token_evidence[(general, token)][g].add((family, d))
    ctx.evidence["v14_variant"] = {
        "original": original,
        "raw": raw,
        "signatures": signatures,
        "vocabulary": vocabulary,
        "relations": relations,
        "family_values": family_values,
        "value_families": value_families,
        "hierarchy": hierarchy,
        "token_evidence": token_evidence,
        "cache": {},
        "rank_cache": {},
    }
    trace(
        "PREPARED:",
        ctx.resolution_stage["label"],
        "| Hierarchy relations:",
        len(relations),
        "| Observed mappings:",
        len(hierarchy),
        "| Learned tokens:",
        len(token_evidence),
    )
    return result
