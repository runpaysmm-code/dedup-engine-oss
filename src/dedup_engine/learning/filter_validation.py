"""Filter validation."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from dedup_engine.config.matching import (
    JINA_THRESHOLD,
    V5_FILTER_SAMPLE,
    V6_FILTER_OVERLAP,
    V7_FILTER_MIN_OVERLAP,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import trace
from dedup_engine.learning.compound_patterns import numeric_equivalent
from dedup_engine.learning.value_similarity import ensure_context_embeddings
from dedup_engine.matching.semantic_values import cosine
from dedup_engine.normalization import (
    text_hygiene,
)
from dedup_engine.normalization.specification_values import (
    dynamic_signature,
    value_type,
)


def validate_filter_pairs(ctx: JobContext):
    profiles = defaultdict(Counter)
    occurrences = defaultdict(lambda: defaultdict(set))
    for record in ctx.records:
        f = record["filter"]
        group_names = ctx.name_members.get(f, {f[1]})
        if len(group_names) < 2:
            continue
        name = record.get("name")
        if name not in group_names:
            raw_name = record.get("raw_name")
            if not isinstance(raw_name, str):
                continue
            name = text_hygiene(raw_name)
            if name not in group_names:
                continue
        value = record["value"]
        if not isinstance(value, str):
            continue
        profiles[(f, name)][value] += 1
        occurrences[(f, name)][record["pid"]].add(value)
    jobs = []
    required_texts = set()
    for f, names in ctx.name_members.items():
        if len(names) < 2:
            continue
        for a, b in combinations(sorted(names), 2):
            pa = profiles[(f, a)]
            pb = profiles[(f, b)]
            if not pa or not pb:
                ctx.hierarchy_audit["filter_validation"].append(
                    {"filter": f, "a": a, "b": b, "status": "insufficient_profile"}
                )
                continue
            va = [value for value, _ in pa.most_common(V5_FILTER_SAMPLE)]
            vb = [value for value, _ in pb.most_common(V5_FILTER_SAMPLE)]
            jobs.append((f, a, b, pa, pb, va, vb))
            required_texts.update(f"{a}: {value}" for value in va)
            required_texts.update(f"{b}: {value}" for value in vb)
    ensure_context_embeddings(ctx, required_texts)
    for f, a, b, pa, pb, va, vb in jobs:
        ma = np.stack([ctx.context_embeddings[f"{a}: {value}"] for value in va])
        mb = np.stack([ctx.context_embeddings[f"{b}: {value}"] for value in vb])
        scores = ma @ mb.T
        # Do not count incompatible numeric values
        # as contextual supporting evidence.
        for i, x in enumerate(va):
            for j, y in enumerate(vb):
                if dynamic_signature(x) != dynamic_signature(y) or value_type(x) != value_type(y):
                    scores[i, j] = -1.0
        coverage_a = float(np.mean(scores.max(axis=1) >= JINA_THRESHOLD))
        coverage_b = float(np.mean(scores.max(axis=0) >= JINA_THRESHOLD))
        semantic_overlap = min(coverage_a, coverage_b)
        shared_values = set(pa) & set(pb)
        exact_overlap = len(shared_values) / min(len(pa), len(pb))
        oa = occurrences[(f, a)]
        ob = occurrences[(f, b)]
        shared_products = oa.keys() & ob.keys()
        contradictions = sum(not bool(oa[pid] & ob[pid]) for pid in shared_products)
        if contradictions:
            status = "review_cooccurring_conflicts"
        elif exact_overlap < 0.50 and semantic_overlap < 0.50:
            status = "review_low_profile_overlap"
        else:
            status = "no_conflict_detected"
        ctx.hierarchy_audit["filter_validation"].append(
            {
                "filter": f,
                "a": a,
                "b": b,
                "name_cosine": cosine(ctx, a, b),
                "exact_overlap": exact_overlap,
                "semantic_overlap": semantic_overlap,
                "shared_products": len(shared_products),
                "contradictions": contradictions,
                "values_a": va,
                "values_b": vb,
                "status": status,
            }
        )


def validate_filter_partitions(ctx: JobContext):
    findings = []
    validate_filter_pairs(ctx)
    for entry in ctx.hierarchy_audit["filter_validation"]:
        f = entry["filter"]
        a = entry["a"]
        b = entry["b"]
        va = entry.get("values_a", [])
        vb = entry.get("values_b", [])
        if not va or not vb:
            findings.append(dict(filter=f, names=(a, b), status="insufficient_profile"))
            continue
        exact = np.zeros((len(va), len(vb)), dtype=bool)
        semantic = np.zeros_like(exact)
        numeric_matches = []
        for i, x in enumerate(va):
            for j, y in enumerate(vb):
                equivalent = numeric_equivalent(ctx, f, x, y)
                if equivalent:
                    exact[i, j] = True
                    semantic[i, j] = True
                    if x != y:
                        numeric_matches.append((x, y))
                    continue
                if dynamic_signature(x) != dynamic_signature(y) or value_type(x) != value_type(y):
                    continue
                score = float(
                    np.dot(ctx.context_embeddings[f"{a}: {x}"], ctx.context_embeddings[f"{b}: {y}"])
                )
                semantic[i, j] = score >= JINA_THRESHOLD
        exact_ab = float(exact.any(axis=1).mean())
        exact_ba = float(exact.any(axis=0).mean())
        semantic_ab = float(semantic.any(axis=1).mean())
        semantic_ba = float(semantic.any(axis=0).mean())
        bidirectional_exact = min(exact_ab, exact_ba)
        bidirectional_semantic = min(semantic_ab, semantic_ba)
        if entry.get("contradictions", 0):
            status = "review_cooccurring_conflicts"
        elif min(len(va), len(vb)) < 3:
            status = "review_sparse_profile"
        elif bidirectional_exact < V6_FILTER_OVERLAP and bidirectional_semantic < V6_FILTER_OVERLAP:
            status = "review_bidirectional_overlap"
        else:
            status = "no_conflict_detected"
        findings.append(
            dict(
                filter=f,
                names=(a, b),
                old_status=entry.get("status"),
                status=status,
                exact_a_to_b=exact_ab,
                exact_b_to_a=exact_ba,
                semantic_a_to_b=semantic_ab,
                semantic_b_to_a=semantic_ba,
                numeric_matches=numeric_matches,
                values_a=va,
                values_b=vb,
            )
        )
    return findings


def plan_filter_correction(findings):
    groups = defaultdict(list)
    for entry in findings:
        if "names" in entry:
            groups[entry["filter"]].append(entry)
    correction = {}
    for f, entries in groups.items():
        # Only reconsider groups containing at least
        # one clearly unsupported name association.
        strong_negative = any(
            min(entry.get("exact_a_to_b", 1), entry.get("exact_b_to_a", 1)) == 0
            and min(entry.get("semantic_a_to_b", 1), entry.get("semantic_b_to_a", 1)) == 0
            for entry in entries
        )
        if not strong_negative:
            continue
        names = sorted({name for entry in entries for name in entry["names"]})
        compatibility = {}
        for entry in entries:
            a, b = entry["names"]
            exact = min(entry.get("exact_a_to_b", 0), entry.get("exact_b_to_a", 0))
            semantic = min(entry.get("semantic_a_to_b", 0), entry.get("semantic_b_to_a", 0))
            sparse = min(len(entry.get("values_a", [])), len(entry.get("values_b", []))) < 3
            allowed = (
                not sparse
                and entry.get("status") == "no_conflict_detected"
                and max(exact, semantic) >= V7_FILTER_MIN_OVERLAP
            )
            compatibility[tuple(sorted((a, b)))] = allowed
            trace(
                "FILTER COMPATIBILITY",
                f,
                a,
                "<->",
                b,
                "| Exact:",
                exact,
                "| Semantic:",
                semantic,
                "| Sparse:",
                sparse,
                "| Allowed:",
                allowed,
            )
        # Complete-link groups:
        # every member must be compatible with
        # every other member.
        partitions = [{name} for name in names]
        changed = True
        while changed:
            changed = False
            for i in range(len(partitions)):
                for j in range(i + 1, len(partitions)):
                    compatible = all(
                        compatibility.get(tuple(sorted((a, b))), False)
                        for a in partitions[i]
                        for b in partitions[j]
                    )
                    if compatible:
                        partitions[i].update(partitions[j])
                        partitions.pop(j)
                        changed = True
                        break
                if changed:
                    break
        if len(partitions) > 1:
            correction[f] = partitions
    return correction


def partition_names(ctx: JobContext):
    # Verify the actual runtime mapping schema.
    for f, partitions in ctx.filter_partitions.items():
        original_names = set().union(*partitions)
        assert f in ctx.name_members
        assert set(ctx.name_members[f]) == original_names, ("Filter group changed before correction", f)
        old_values = {name: ctx.name_map[(f[0], name)] for name in original_names}
        for old in old_values.values():
            assert old == f or old == f[1], ("Unexpected name_map structure", old)
        ctx.name_members.pop(f)
        for group in partitions:
            representative = f[1] if f[1] in group else min(group)
            new_f = (f[0], representative)
            ctx.name_members[new_f] = set(group)
            for name in group:
                old = old_values[name]
                ctx.name_map[(f[0], name)] = new_f if isinstance(old, tuple) else representative
            trace("FILTER PARTITION CREATED:", new_f, sorted(group))
    ctx.prefix_audit["filter_correction_applied"] = True
