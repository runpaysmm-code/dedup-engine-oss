"""Review-only canonical projection. No matching, learning or raw-input mutation."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import json

from dedup_engine.catalog.specification_facets import _field_values
from dedup_engine.config.global_config import NEGATIONS, FALSE_VALUES
from dedup_engine.extraction.identity.v2 import KEYS, key, valid
from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok, find
from dedup_engine.learning.component_evidence import extract
from dedup_engine.learning.component_mapping import compare, discover, index
from dedup_engine.normalization.text import is_missing, text_hygiene
from dedup_engine.storage.specifications import parse_specs


def field_names(field, name_members):
    return {text_hygiene(n) for n in set(name_members.get(field, ())) | {field[1]}}


def observations(attr, members, products, names):
    """Preserve engine provenance; resolve original field names only from raw input."""
    rows = []
    for direction in ("present", "absent"):
        for value, evidence in sorted(attr[direction].items(), key=lambda x: str(x[0])):
            for e in evidence:
                pid = e.get("pid")
                if pid not in members:
                    raise ValueError("Foreign canonical evidence")
                raw = e.get("raw")
                raw_keys = sorted({str(k) for k, v in parse_specs(products[pid])
                                   if isinstance(k, str) and text_hygiene(k) in names and v == raw})
                rows.append({"offer_id": pid, "store_id": products[pid]["store_id"],
                             "raw_fields": raw_keys, "raw_value": raw,
                             "normalized_value": value, "source": e.get("source"),
                             "direction": direction})
    # Duplicate observations do not add votes.
    unique = {}
    for row in rows:
        unique[json.dumps(row, sort_keys=True, ensure_ascii=False)] = row
    return [unique[k] for k in sorted(unique)]


def select_value(attr, members, products, field, pair_results, boolean_true):
    """Require one unambiguous direct vote per store and explicit accepted soft evidence.

    Ties, absent assertions, derived-only values and unverified disagreements abstain.
    """
    if attr["absent"] or boolean_true in attr["present"]:
        return None, {}, "polarity_or_boolean"
    values = {v for v in attr["present"] if isinstance(v, str) and not is_missing(v)}
    if len(values) < 2:
        return None, {}, "not_conflicting"
    direct = defaultdict(set)
    for value in values:
        for e in attr["present"][value]:
            if e.get("pid") not in members:
                raise ValueError("Foreign canonical evidence")
            if e.get("source") in {"original", "list"} and not is_missing(e.get("raw")):
                direct[e["pid"]].add(value)
    observed = defaultdict(set)
    for value in values:
        for e in attr["present"][value]:
            observed[e["pid"]].add(value)
    if any(len(v) != 1 for v in observed.values()):
        return None, {}, "ambiguous_offer"
    if set().union(*direct.values()) != values:
        return None, {}, "not_all_values_direct"
    votes = defaultdict(set)
    for pid, vals in direct.items():
        votes[next(iter(vals))].add(products[pid]["store_id"])
    counts = {v: len(stores) for v, stores in sorted(votes.items())}
    if sum(counts.values()) != len(direct):
        return None, counts, "duplicate_store"
    for a, b in combinations(sorted(direct), 2):
        va, vb = next(iter(direct[a])), next(iter(direct[b]))
        if va == vb:
            continue
        result = pair_results.get((a, b), {})
        soft = result.get("soft", ())
        if (result.get("status") != "eligible" or result.get("hard")
                or not any(c[0] == field and {c[1], c[2]} == {va, vb} for c in soft)):
            return None, counts, "not_confirmed_soft"
    ranked = sorted(counts, key=lambda v: (-counts[v], v))
    if counts[ranked[0]] == counts[ranked[1]]:
        return None, counts, "tie"
    return ranked[0], counts, "distinct_store_support"


def title_tie_break(attr, members, products, field, counts, title_support):
    """Use corroborated, field-specific literal text only after a valid vote tie.

    At least two different stores must supply the same unambiguous text
    as the complete literal suffix after their uniquely located explicit Model, including a store
    that did not directly vote for the winner. Numeric/identifier-like
    values, competing title evidence and ambiguous field roles abstain.
    A selected value remains provisional and is never fed to matching.
    """
    if not title_support or len(counts) < 2:
        return None, []
    maximum = max(counts.values())
    leaders = {v for v, n in counts.items() if n == maximum}
    if len(leaders) < 2:
        return None, []
    # Only direct, literal raw scalar phrases are valid text witnesses.
    phrases = defaultdict(set)
    negative_tokens = {t for value in NEGATIONS | FALSE_VALUES for t in tok(value)}
    direct_stores = defaultdict(set)
    for v, evidence in attr["present"].items():
        for e in evidence:
            pid = e.get("pid")
            if pid not in members:
                raise ValueError("Foreign canonical evidence")
            if e.get("source") in {"original", "list"}:
                direct_stores[v].add(products[pid]["store_id"])
            if e.get("source") != "original" or not isinstance(e.get("raw"), str):
                continue
            raw = e["raw"]
            span = tok(raw)
            if (len(span) >= 2 and all(t.isalpha() for t in text_hygiene(raw).split())
                    and not set(span) & negative_tokens):
                phrases[v].add((span, raw))
    possibilities = []
    for winner in sorted(leaders):
        if not phrases[winner]:
            continue
        witnesses = []
        rejected = False
        for pid in sorted(members):
            found = title_support.get(pid, {})
            hits = set(found.get(field, ()))
            if hits and hits != {winner}:
                rejected = True
                break
            if not hits:
                continue
            # Do not treat one ambiguous token span as support for multiple fields.
            if any(winner in vals for f, vals in found.items() if f != field):
                rejected = True
                break
            product = products[pid]
            title = tok(product.get("title") or "")
            models = {tok(v) for k, v in parse_specs(product)
                      if isinstance(k, str) and key(k) in KEYS["model"] and valid(v, "model")}
            if len(models) != 1:
                continue
            model = next(iter(models))
            mh = find(title, model)
            if len(mh) != 1:
                continue
            start = mh[0] + len(model)
            literal_matches = {(span, pos[0]) for span, raw in phrases[winner]
                               if len((pos := find(title, span))) == 1 and pos[0] == start
                               and title[start:] == span}
            if len(literal_matches) != 1:
                continue
            span, pos = next(iter(literal_matches))
            # A second field with the same literal observation is ambiguous too.
            if any(isinstance(k, str) and key(k) in KEYS["brand"] | KEYS["model"]
                   and isinstance(v, str) and find(tok(v), span) for k,v in parse_specs(product)):
                continue
            raw = min(raw for tokens, raw in phrases[winner] if tokens == span)
            witnesses.append({"offer_id": pid, "store_id": product["store_id"],
                              "raw_value": raw, "normalized_value": winner,
                              "source": "title", "title": product.get("title") or ""})
        stores = {w["store_id"] for w in witnesses}
        if not rejected and len(stores) >= 2 and stores - direct_stores[winner]:
            possibilities.append((winner, witnesses))
    return possibilities[0] if len(possibilities) == 1 else (None, [])


def extend_multi_values(attr, members, products, existing, pair_results, boolean_true):
    """Conservative subset-list extension, never an unrestricted union.

    Require nested explicit lists, a published intersection, no negatives or
    ambiguous evidence, and corroboration by a strict majority of reporting
    stores (at least two). A provisional result retains the review tag.
    """
    if not existing or attr["absent"] or boolean_true in attr["present"]:
        return [], {}
    by_pid = defaultdict(set)
    list_by_raw = defaultdict(set)
    for value, evidence in attr["present"].items():
        if not isinstance(value, str) or is_missing(value):
            return [], {}
        for e in evidence:
            pid = e.get("pid")
            if pid not in members or e.get("source") != "list" or is_missing(e.get("raw")):
                return [], {}
            by_pid[pid].add(value)
            list_by_raw[pid, str(e["raw"])].add(value)
    if len(by_pid) < 3 or len({products[pid]["store_id"] for pid in by_pid}) != len(by_pid):
        return [], {}
    if any(not any(p == pid and vs == values for (p, _), vs in list_by_raw.items())
           for pid, values in by_pid.items()):
        return [], {}
    for a, b in combinations(sorted(by_pid), 2):
        va, vb = by_pid[a], by_pid[b]
        if not (va <= vb or vb <= va):
            return [], {}
        result = pair_results.get((a, b), {})
        if result.get("status") != "eligible" or result.get("hard"):
            return [], {}
    common = set.intersection(*by_pid.values())
    if common != set(existing):
        return [], {}
    votes = Counter(v for values in by_pid.values() for v in values)
    added = sorted(v for v, count in votes.items()
                   if v not in common and count >= 2 and count * 2 > len(by_pid))
    return added, dict(sorted(votes.items()))


def _compound_conflicts(items, products, evidence, relations):
    """Report learned structural disagreements, never infer positional meanings."""
    offers = index(evidence)
    by_member = {pid: item for item in items for pid in item["members"]}
    found = defaultdict(list)
    for relation in relations.values():
        category, source_store, field, domain, arity = relation.source
        for (cat, store, pid), fields in offers.items():
            if (cat, store) != (category, source_store):
                continue
            source = fields.get(field)
            if not source or source[0] != domain or len(source[1]) != arity:
                continue
            item = by_member[pid]
            for other in item["members"]:
                if other == pid or str(products[other]["store_id"]) != relation.target_store:
                    continue
                target = offers.get((category, relation.target_store, other), {})
                scalars = {f: v[1][0] for f, v in target.items()
                           if v[0] == domain and len(v[1]) == 1}
                if compare(source[1], scalars, relation.fields)[0] != "conflict":
                    continue
                raw = []
                for offer_id, names in ((pid, {field}), (other, set(relation.fields))):
                    for k, value in parse_specs(products[offer_id]):
                        if isinstance(k, str) and text_hygiene(k) in names:
                            raw.append({"offer_id": offer_id, "store_id": products[offer_id]["store_id"],
                                        "raw_field": k, "raw_value": value})
                found[item["id"]].append({"type": "compound_component_conflict",
                    "source_field": field, "component_fields": list(relation.fields),
                    "distinct_signature_overlap": relation.overlap,
                    "runner_up_overlap": relation.runner_up,
                    "observations": raw, "selected_value": None})
    return found


def project_review(public, canonical_records, products, multi_filters, name_members,
                   pair_results, *, boolean_true, title_support=None):
    """Standalone entrypoint: build and discard current-job physical evidence."""
    evidence, _ = extract(products)
    relations, _ = discover(evidence)
    return _project_review(public, canonical_records, products, multi_filters, name_members,
                           pair_results, boolean_true=boolean_true, evidence=evidence, relations=relations,
                           title_support=title_support)


def _project_review(public, canonical_records, products, multi_filters, name_members,
                    pair_results, *, boolean_true, evidence, relations, title_support=None):
    """Enrich the accepted partition with selection, provenance and review tags.

    Public additions are limited to selected singular Soft Conflicts and
    corroborated nested multi-value lists.
    Ordinary rejected candidate pairs are not product-level errors.
    """
    out = deepcopy(public)
    records = {r["canonical_id"]: r for r in canonical_records}
    if len(records) != len(canonical_records) or len({p["id"] for p in out["products"]}) != len(out["products"]) or set(records) != {p["id"] for p in out["products"]}:
        raise ValueError("Canonical IDs differ")
    if sorted(pid for p in out["products"] for pid in p["members"]) != list(range(len(products))):
        raise ValueError("Invalid offer partition")
    structural = _compound_conflicts(out["products"], products, evidence, relations)
    counters = Counter()
    identity = KEYS["brand"] | KEYS["model"]
    for item in out["products"]:
        rec = records[item["id"]]
        members = set(item["members"])
        if sorted(members) != sorted(rec["members"]) or len(members) != len(item["members"]):
            raise ValueError("Invalid canonical membership")
        merged = len(members) > 1 and rec["status"] == "merged"
        tags = set()
        conflicts = []
        if rec["status"] in {"ambiguous", "conflict"}:
            tags.add("matching_ambiguous" if rec["status"] == "ambiguous" else "internal_conflict")
        soft_fields = defaultdict(list)
        if merged:
            if len({products[i]["store_id"] for i in members}) != len(members):
                raise ValueError("Same-store canonical group")
            for a, b in combinations(sorted(members), 2):
                result = pair_results.get((a, b))
                if result and (result.get("hard") or result.get("status") != "eligible"):
                    raise ValueError("Rejected pair in approved group")
                for f, va, vb, penalty in (result or {}).get("soft", ()):
                    soft_fields[f].append({"offers": [a, b], "values": [va, vb], "penalty": penalty})
        existing = {s["name"] for s in item["specifications"]}
        for field, attr in sorted(rec["attributes"].items(), key=lambda x: str(x[0])):
            names = field_names(field, name_members)
            pending = field in rec.get("review_pending", {})
            _, reason = _field_values(attr, members, field in multi_filters, pending, boolean_true)
            conflict_reason = reason in {"review_pending", "single_value_conflict", "polarity_conflict",
                                        "unresolved_multi_observation", "no_safe_multi_value", "partial_agreement"}
            if not conflict_reason and field not in soft_fields:
                continue
            tags.add("specification_conflict")
            if field in soft_fields:
                tags.add("soft_conflict")
            selected, votes, decision = None, {}, "withheld"
            title_witnesses = []
            if (merged and pending and field in soft_fields and field not in multi_filters
                    and field[1] not in existing and not any(key(n) in identity for n in names)):
                selected, votes, decision = select_value(attr, members, products, field, pair_results, boolean_true)
                if decision == "tie":
                    selected, title_witnesses = title_tie_break(
                        attr, members, products, field, votes, title_support)
                    if selected is not None:
                        decision = "cross_store_title_corroboration"
                        tags.add("canonical_value_title_tie_break")
                counters["selection_" + decision] += 1
                if selected is not None:
                    item["specifications"].append({"category_id": field[0], "name": field[1], "values": [selected]})
                    existing.add(field[1])
                    counters["selected_fields"] += 1
                    tags.add("canonical_value_selected")
                else:
                    tags.add("canonical_value_unresolved")
            added_multi = []
            if (merged and field in multi_filters and reason == "partial_agreement"
                    and not any(key(n) in identity for n in names)):
                spec = next((s for s in item["specifications"] if s["name"] == field[1]), None)
                if spec is not None:
                    added_multi, multi_votes = extend_multi_values(
                        attr, members, products, spec["values"], pair_results, boolean_true)
                    if added_multi:
                        spec["values"] = sorted(set(spec["values"]) | set(added_multi))
                        votes = multi_votes
                        decision = "corroborated_nested_lists"
                        tags.add("multi_value_inherited")
                        counters["multi_value_fields_extended"] += 1
                        counters["multi_values_added"] += len(added_multi)
            conflicts.append({"type": "soft_conflict" if field in soft_fields else reason,
                              "field": field[1], "category_id": field[0], "selected_value": selected,
                              "selection_reason": decision, "store_votes": votes, "additional_multi_values": added_multi,
                              "pair_evidence": soft_fields.get(field, []),
                              "observations": observations(attr, members, products, names)})
            if title_witnesses:
                conflicts[-1]["title_witnesses"] = title_witnesses
        if item["id"] in structural:
            tags.add("compound_component_conflict")
            conflicts.extend(structural[item["id"]])
        item["specifications"].sort(key=lambda s: str((s["category_id"], s["name"])))
        item["matching_status"] = rec["status"]
        item["review_required"] = bool(tags)
        item["review_tags"] = sorted(tags)
        item["conflicts"] = conflicts
        counters.update(tags)
        counters["review_products"] += bool(tags)
    facets = defaultdict(set)
    for item in out["products"]:
        for spec in item["specifications"]:
            for value in spec["values"]:
                facets[spec["category_id"], spec["name"], value].add(item["id"])
    out["filters"]["specification"] = [
        {"category_id": c, "name": n, "value": v, "canonical_ids": sorted(ids)}
        for (c, n, v), ids in sorted(facets.items(), key=lambda x: str(x[0]))]
    return out, dict(sorted(counters.items()))
