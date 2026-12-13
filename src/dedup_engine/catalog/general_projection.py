"""Derive general filter labels independently of optional detail display."""
from collections import defaultdict
from types import MappingProxyType

from dedup_engine.learning.hierarchical_values import contains, safe_text, tokens, word_splits


def freeze(hierarchy, published):
    """Use the existing current-job hierarchy and its semantic and support gates."""
    options = defaultdict(list)
    for detail, general in sorted(hierarchy.relations):
        if detail[0] != general[0] or general not in published:
            continue
        learned = hierarchy.learn(detail, general)
        vocabulary = published[general]
        for child in vocabulary:
            parent = learned["root"](child)
            if parent != child:
                # A mixed expression must not collapse into just one of its bases.
                bases = {v for v in vocabulary if v != child and safe_text(v)
                         and contains(tokens(child), tokens(v))}
                if (parent not in vocabulary or not safe_text(child) or
                        any(learned["root"](v) != parent for v in bases)):
                    parent = child
            options[general, child].append(parent)
    return MappingProxyType({k: v[0] for k, v in options.items()
                             if len(set(v)) == 1 and v[0] != k[1]})


def model_key(item):
    identity = item.get("identity", {})
    models = identity.get("model_candidates", ())
    if len(models) == 1 and identity.get("brand_status") != "BRAND_CONFLICT":
        return tokens(models[0])
    return ()


def supported_split(original, parts, state, index, family, detail, general, value):
    if not family or not index or not safe_text(" ".join(parts)):
        return False
    if (parts[:-2] != original[:-1] or "".join(parts[-2:]) != original[-1]):
        return False
    # Check every plausible boundary, including ones discarded by the
    # resolver's preference for components already present in its vocabulary.
    splits = set()
    for word in original:
        for left, right in word_splits(word):
            if (left in state["accepted"] or right in state["accepted"]
                    or (detail, general, (left, right)) in index):
                splits.add((left, right))
    if splits != {parts[-2:]}:
        return False
    witnesses = index.get((detail, general, parts[-2:]), ())
    return ({label for _, label in witnesses} == {value}
            and any(other and other != family for other, _ in witnesses))


def terminal_evidence(hierarchy, relations):
    """Index observed endings once per field relation, including contradictory ones."""
    witnesses = defaultdict(set)
    support = defaultdict(set)
    for detail, general in sorted(relations):
        state = hierarchy.learn(detail, general)
        for family, text, value in state["rows"]:
            words = tokens(text)
            if len(words) < 2:
                continue
            root = state["root"](value)
            witnesses[detail, general, words[-2:]].add((family, root))
            support[detail, general, words[-1]].add((family, text, root))
    confirmed = {}
    for key, rows in support.items():
        labels = {v for _, _, v in rows}
        if (len(labels) == 1 and len({f for f, _, _ in rows}) >= hierarchy.min_families
                and len({x for _, x, _ in rows}) >= hierarchy.min_expressions):
            confirmed[key] = next(iter(labels))
    return witnesses, confirmed


def title_candidate(h, general, trace, vocabulary, confirmed):
    """Only relax the modifier requirement, never the global-class check."""
    if (trace.get("method") != "title_role_abstain" or
            trace.get("resolution_status") != "learned_token" or
            trace.get("role_decision") != "modifier_role_unconfirmed"):
        return None
    detail = tuple(trace["detail_field"])
    fragment = trace.get("fragment")
    value = trace.get("global_candidate")
    if not safe_text(fragment) or value not in vocabulary or (detail, general) not in h.relations:
        return None
    # The earlier leave-family-out resolver already checked the class token
    # and ambiguity. Recheck against all known competing labels for vetoes.
    state = h.learn(detail, general)
    resolved = h.resolve(detail, general, fragment)
    parts = tokens(resolved.get("specific", ""))
    if (resolved.get("global_value") != value or len(parts) < 2
            or "".join(parts) != "".join(tokens(fragment))
            or state["accepted"].get(parts[-1], (None,))[0] != value):
        return None
    if any(t in state["accepted"] or h.semantic(general, t, state["targets"])[0]
           for t in parts[:-1]):
        return None
    if any(tokens(x) == parts and state["root"](y) != value for _, x, y in state["rows"]):
        return None

    if confirmed.get((detail, general, parts[-1])) != value:
        return None
    if h.semantic(general, parts[-1], state["targets"])[0] != value:
        return None
    return parts


def recover_titles(items, h, review, records, vocabulary):
    """Freeze spaced evidence before considering any joined word."""
    pending = []
    relations = set()
    for entry in review:
        if entry.get("status") != "unresolved" or len(entry["offer_evidence"]) != 1:
            continue
        trace = entry["offer_evidence"][0]
        if trace.get("role_decision") != "modifier_role_unconfirmed" or not trace.get("detail_field"):
            continue
        general = tuple(entry["field"])
        detail = tuple(trace["detail_field"])
        if (detail, general) not in h.relations:
            continue
        item = items[entry["canonical_id"]]
        if (item["members"] != [trace["offer_id"]] or
                any((s["category_id"], s["name"]) == general for s in item["specifications"])):
            continue
        rec = records[item["id"]]
        attr = rec["attributes"].get(general, {})
        value = trace.get("global_candidate")
        if (general in rec["review_pending"] or attr.get("absent")
                or set(attr.get("present", {})) - {value}):
            continue
        pending.append((entry, item, trace, detail, general, value))
        relations.add((detail, general))

    witnesses, confirmed = terminal_evidence(h, relations)
    accepted, joined = [], []
    for entry, item, trace, detail, general, value in pending:
        parts = title_candidate(h, general, trace, vocabulary.get(general, ()), confirmed)
        if not parts:
            continue
        original = tokens(trace["fragment"])
        family = model_key(item)
        if original == parts:
            if family:
                witnesses[detail, general, parts[-2:]].add((family, value))
            accepted.append((entry, item, general, value, "terminal"))
        else:
            joined.append((entry, item, detail, general, value, original, parts, family))
    for entry, item, detail, general, value, original, parts, family in joined:
        if supported_split(original, parts, h.learn(detail, general), witnesses,
                           family, detail, general, value):
            accepted.append((entry, item, general, value, "segmented"))
    return accepted


def project_general(products, hierarchy, review, records, published, counts):
    """Update the job's output copy only, before the single final index build."""
    mapping = freeze(hierarchy, published)
    vocabulary = {
        field: {mapping.get((field, v), v) for v in published.get(field, ())}
        for field in {general for _, general in hierarchy.relations}
    }
    by_id = {item["id"]: item for item in products}
    proposals = recover_titles(by_id, hierarchy, review, records, vocabulary)
    apply_parents(products, mapping, counts)
    for entry in review:
        if "values" in entry:
            field = tuple(entry["field"])
            entry["values"] = sorted({mapping.get((field, v), v) for v in entry["values"]})
    for entry, item, general, value, method in proposals:
        item["specifications"].append(dict(category_id=general[0], name=general[1], values=[value]))
        counts[entry.pop("status")] -= 1
        counts[method + "_recovered"] += 1
        counts["new_fields"] += 1
        counts["new_memberships"] += 1
        entry.update(values=[value], recovery_method=method)
    return mapping


def apply_parents(products, mapping, counts):
    if not mapping:
        return
    fields = {field for field, _ in mapping}
    for item in products:
        for spec in item["specifications"]:
            field = (spec["category_id"], spec["name"])
            if field not in fields:
                continue
            old = spec["values"]
            new = {mapping.get((field, v), v) for v in old}
            if new != set(old):
                counts["parent_fields"] += 1
                spec["values"] = sorted(new)
