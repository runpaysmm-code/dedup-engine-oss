"""Independent public specification projection from current-run canonical evidence.

This layer does not learn semantic aliases, change matching, or write learned
state. It withholds unresolved fields without dropping the product.
"""
from collections import defaultdict
from copy import deepcopy

from dedup_engine.extraction.identity.v2 import KEYS, key
from dedup_engine.normalization.text import is_missing


def _supported(evidence, members, direct_only):
    return [e for e in evidence
            if e.get("pid") in members and not is_missing(e.get("raw"))
            and (e.get("source") in {"original", "list"} if direct_only
                 else e.get("source") in {"original", "list", "boolean_mapping", "title"})]


def _field_values(attr, members, multi, pending, boolean_true):
    # Do not reuse a review-pending single-valued field as a public facet.
    if pending:
        return [], "review_pending"
    positive = {}
    negative = {}
    for direction, target in (("present", positive), ("absent", negative)):
        for value, evidence in attr[direction].items():
            if isinstance(value, str) and not is_missing(value):
                valid = _supported(evidence, members, False)
                if valid:
                    target[value] = valid
    # Derived observations can veto publication but never authorize it alone.
    direct = {v: _supported(es, members, True) for v, es in positive.items()}
    direct = {v: es for v, es in direct.items() if es}
    negative_direct = {v for v, es in negative.items() if _supported(es, members, True)}
    concrete = set(positive) - {boolean_true}
    disputed = set(positive) & set(negative)
    if boolean_true in negative and positive:
        return [], "polarity_conflict"
    if not multi:
        if disputed:
            return [], "polarity_conflict"
        if len(concrete) > 1:
            return [], "single_value_conflict"
        if concrete:
            v = next(iter(concrete))
            return ([v], "published") if v in direct else ([], "inferred_only")
        if boolean_true in direct:
            return ["este"], "published"
        if boolean_true in negative_direct:
            return ["nu"], "published"
        return [], "no_direct_evidence"

    # Multi-value role is inherited from the current engine. Distinct values
    # within one offer require explicit list provenance, not repeated keys.
    by_pid = defaultdict(set)
    list_raw = defaultdict(set)
    for v, evidence in direct.items():
        if v == boolean_true:
            continue
        for e in evidence:
            pid = e["pid"]
            by_pid[pid].add(v)
            if e["source"] == "list":
                list_raw[pid, str(e["raw"])].add(v)
    for pid, values in by_pid.items():
        if len(values) > 1 and not any(p == pid and vs >= values for (p, _), vs in list_raw.items()):
            return [], "unresolved_multi_observation"
    if by_pid:
        # Without reliable list-completeness semantics, keep only agreement
        # among offers that report concrete values. Missing field != absence.
        common = set.intersection(*by_pid.values())
        safe = common - set(negative)
        if safe:
            return sorted(safe), "partial_agreement" if safe != concrete else "published"
        return [], "no_safe_multi_value"
    if not concrete and boolean_true in direct and not disputed:
        return ["este"], "published"
    if not positive and boolean_true in negative_direct:
        return ["nu"], "published"
    return [], "no_direct_evidence"


def project_specifications(public_catalog, canonical_records, multi_filters, name_members, products, *, boolean_true):
    """Return (public catalog with facets, aggregate diagnostics).

    Input canonical records must come from this job's matching engine. The
    original catalog and raw observations are untouched; decisions are local.
    Brand/Model fields (including current mapped aliases) use the separate
    identity policy. The output contains no learned alias table or raw evidence.
    """
    out = deepcopy(public_catalog)
    by_id = {}
    for record in canonical_records:
        cid = record["canonical_id"]
        if cid in by_id:
            raise ValueError("Duplicate canonical record")
        by_id[cid] = record
    expected_ids = {p["id"] for p in out["products"]}
    if len(expected_ids) != len(out["products"]) or set(by_id) != expected_ids:
        raise ValueError("Canonical record IDs differ from public catalog")
    seen = []
    facets = defaultdict(set)
    counts = defaultdict(int)
    identity = KEYS["brand"] | KEYS["model"]
    for product in out["products"]:
        rec = by_id[product["id"]]
        members = set(product["members"])
        if sorted(rec["members"]) != sorted(product["members"]):
            raise ValueError("Canonical membership differs")
        if not members or len(members) != len(product["members"]) or any(type(i) is not int or not 0 <= i < len(products) for i in members):
            raise ValueError("Invalid canonical members")
        seen.extend(members)
        categories = {products[i]["category_id"] for i in members}
        if len(categories) != 1:
            raise ValueError("Cross-category canonical group")
        category = next(iter(categories))
        fields = []
        for f, attr in sorted(rec["attributes"].items(), key=lambda item: str(item[0])):
            if not isinstance(f, tuple) or len(f) != 2 or f[0] != category or not isinstance(f[1], str):
                raise ValueError("Invalid canonical filter scope")
            names = set(name_members.get(f, ())) | {f[1]}
            if any(key(n) in identity for n in names):
                counts["identity_excluded"] += 1
                continue
            values, reason = _field_values(attr, members, f in multi_filters,
                                            f in rec.get("review_pending", {}), boolean_true)
            counts[reason] += 1
            if values:
                fields.append({"category_id": category, "name": f[1], "values": values})
                for value in values:
                    facets[category, f[1], value].add(product["id"])
        product["specifications"] = fields
    if sorted(seen) != list(range(len(products))):
        raise ValueError("Canonical records do not partition the input")
    out["filters"]["specification"] = [
        {"category_id": c, "name": n, "value": v, "canonical_ids": sorted(ids)}
        for (c, n, v), ids in sorted(facets.items(), key=lambda item: str(item[0]))
    ]
    return out, dict(sorted(counts.items()))
