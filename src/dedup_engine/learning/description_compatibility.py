"""Learn T3.1/T4.1 field compatibility from current-job observations."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from dedup_engine.matching.description_compatibility import description_relation


@dataclass(frozen=True)
class DescriptionRelation:
    target: tuple
    source: tuple
    vocabulary: frozenset
    observations: int
    compatible: int
    families: int


def learn_relations(records, audit, signatures, existing_plan, rank,
                    *, name_threshold, value_threshold, agreement, min_families):
    profiles = defaultdict(set)
    for record in records:
        if not record["boolean"] and record["value"]:
            profiles[record["filter"]].add(record["value"])
    used = {f for pair in existing_plan for f in pair}
    proposals, diagnostics = [], []
    # The legacy audit can repeat the same field pair across learning passes.
    unique_rows = {tuple(row["filters"]): row for row in audit}
    for row in unique_rows.values():
        f, g = row["filters"]
        if (f in used or g in used or f[0] != g[0] or row["strict_approved"]
                or row["name_similarity"] < name_threshold):
            continue
        total = row["compared_pairs"]
        if not total:
            continue
        vocabulary = frozenset(profiles[f] | profiles[g])
        families = {tuple(x) for x in row["families"]}
        distinct = set(row["distinct_values"])
        count = row["exact"] + row["equivalent"]
        memo = {}
        for a, b, va, vb, reason in row["different"]:
            if len(va) != 1 or len(vb) != 1:
                continue
            x, y = va[0], vb[0]
            key = tuple(sorted((x, y)))
            if key not in memo:
                memo[key] = description_relation(f, x, y, vocabulary, rank, value_threshold)
            if memo[key] is None:
                continue
            count += 1
            fam = signatures.get(a, {}).get("anchor")
            if fam:
                families.add(tuple(fam))
            distinct.add(x)
        if count <= row["exact"] + row["equivalent"]:
            continue
        diagnostics.append({"target": row["target"], "source": row["source"],
                            "observations": total, "compatible": count,
                            "families": len(families), "distinct": len(distinct)})
        if count / total >= agreement and len(families) >= min_families and len(distinct) >= 3:
            proposals.append(DescriptionRelation(row["target"], row["source"],
                             vocabulary, total, count, len(families)))
    degree = Counter(f for r in proposals for f in (r.target, r.source))
    return tuple(r for r in proposals if degree[r.target] == degree[r.source] == 1), diagnostics
