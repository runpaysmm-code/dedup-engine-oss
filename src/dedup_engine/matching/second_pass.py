"""Resolve isolated variants from frozen evidence in the current job."""

from collections import Counter, defaultdict

from dedup_engine.learning.hierarchical_values import safe_text, tokens
from .ranking import build_rankings, select_mutual_pairs
from .variant_competitor import shared_quantities


def one(values):
    return next(iter(values)) if len(values) == 1 else None


def soft_key(pair, r, p):
    return frozenset(
        (f, x, y) if p == pair[0] else (f, y, x) for f, x, y, _ in r.get("soft", ())
    )


def compatible(fragment, detail, parent, observed, others):
    # A strict whole-token extension must be independently observed as
    # a detail, with a compatible parent in every supporting family.
    phrase, base = tokens(fragment), tokens(detail)
    if not base or len(phrase) <= len(base) or phrase[: len(base)] != base:
        return False
    if not safe_text(fragment) or not safe_text(detail):
        return False
    if any(tokens(x) != base and tokens(x)[: len(base)] == base for x in others):
        return False
    parents = [set(tokens(g)) for g, families in observed.items() if families]
    target = set(tokens(parent))
    if not target or target not in parents:
        return False
    if any(not p or not (p <= target or target <= p) for p in parents):
        return False
    return len({fam for families in observed.values() for fam in families}) >= 2


def propose(groups, ev, state, guard, stores, events, threshold, margin):
    raw = state["raw"]
    sig = state["signatures"]
    tails = state["original"]["tails"]
    taken = {i for group in groups for i in group}
    counts = Counter()
    choices = defaultdict(list)

    def anchor(p):
        s = sig.get(p, {})
        return tuple(s["anchor"]) if s.get("known") and s.get("anchor") else None

    def fields(q, d, g):
        return one(raw[q].get(d, set())), one(raw[q].get(g, set()))

    # Build once, without letting a new proposal teach another one.
    degree = Counter(i for pair, result in ev.items()
                     if result["status"] in {"eligible", "variant_unresolved"} for i in pair)
    references = defaultdict(list)
    for group in groups:
        if len(group) != 2:
            continue
        a, b = key = tuple(sorted(group))
        fam = anchor(a)
        if not fam or fam != anchor(b) or stores[a] == stores[b]:
            continue
        category = guard.products[a]["category_id"]
        if category != guard.products[b]["category_id"]:
            continue
        z = ev.get(key)
        if not z or z["status"] != "eligible" or z["hard"]:
            continue
        for src, dst in (key, key[::-1]):
            if sig[dst].get("raw_confirmed"):
                references[category, fam, stores[src], stores[dst]].append((src, dst, key))

    relations = defaultdict(list)
    for d, g in state["relations"]:
        if d[0] == g[0]:
            relations[frozenset((d, g))].append((d, g))
    ranks = {
        (x["source"], x["filter"]): x["local_rank"]
        for x in events
        if x["kind"] == "local_detail"
    }
    for pair, r in ev.items():
        if r["status"] != "variant_unresolved" or r["hard"] or taken.intersection(pair):
            continue
        unknown = r.get("variant_unknown", ())
        if len(unknown) != 2 or any(degree[i] != 1 for i in pair):
            continue
        x, y = pair
        category = guard.products[x]["category_id"]
        if stores[x] == stores[y] or category != guard.products[y]["category_id"]:
            continue
        options = relations.get(frozenset(f for f, *_ in unknown), ())
        for p, q in (pair, pair[::-1]):
            fam = anchor(q)
            if not fam or fam != anchor(p) or not sig[q].get("raw_confirmed"):
                continue
            if p not in tails or q not in tails:
                continue
            for d, g in options:
                if d[0] != category:
                    continue
                missing_fields = {}
                for f, left, right, why in unknown:
                    a, b = (left, right) if p == pair[0] else (right, left)
                    missing_fields[f] = (a, b, why)
                if set(missing_fields) != {d, g}:
                    continue
                detail, parent = fields(q, d, g)
                if not detail or not parent:
                    continue
                fragment = tails[p]["fragment"]
                a, b, why = missing_fields[d]
                if (
                    why != "uncertain_semantic_equivalence"
                    or a != fragment
                    or b != detail
                ):
                    continue
                u, v, reason = missing_fields[g]
                if (
                    u
                    or reason != "missing_variant_evidence"
                    or set(v) != {parent}
                    or raw[p].get(g)
                ):
                    continue
                lr = ranks.get((p, d), ())
                if (
                    len(lr) < 2
                    or lr[0][1] != detail
                    or lr[0][0] < threshold
                    or lr[0][0] - lr[1][0] < margin
                ):
                    continue
                if tokens(tails[q]["fragment"]) != tokens(detail):
                    continue
                obs = {
                    val: {
                        a
                        for a, i in support
                        if a != fam and sig[i].get("raw_confirmed")
                    }
                    for val, support in state["hierarchy"]
                    .get((d, g, fragment), {})
                    .items()
                }
                others = state["family_values"].get((d, fam), set())
                counts["checked"] += 1
                if not compatible(fragment, detail, parent, obs, others):
                    continue
                counts["text_supported"] += 1
                nums = shared_quantities(p, q, r, guard, state)
                if not nums:
                    continue
                if any(f in nums for f, _, _, _ in r.get("soft", ())):
                    continue
                counts["unique_numeric"] += 1
                refs = []
                conflicts = soft_key(pair, r, p)
                for a, b, key in references.get((d[0], fam, stores[p], stores[q]), ()):
                    z = ev[key]
                    if not conflicts <= soft_key(key, z, a):
                        continue
                    alt = fields(b, d, g)
                    if None in alt or alt[0] == detail or alt[1] == parent:
                        continue
                    if not shared_quantities(a, b, z, guard, state).items() & nums.items():
                        continue
                    refs.append((a, b, alt))
                if len({alt[0] for _, _, alt in refs}) < 2:
                    continue
                choices[pair].append(
                    dict(
                        pair=pair,
                        source=p,
                        target=q,
                        fragment=fragment,
                        detail=detail,
                        parent=parent,
                        refs=refs,
                        local_top=lr[:2],
                        quantities=sorted(nums.items()),
                        external_families=sum(len(a) for a in obs.values()),
                    )
                )
    decisions = [v[0] for v in choices.values() if len(v) == 1]
    return {x["pair"]: "eligible" for x in decisions}, dict(
        checked=counts, decisions=decisions
    )


def resolve_isolated(groups, valid_group, evaluations, state, guard, stores, events,
                     threshold, margin, rank_args, mutual, ambiguous, stats, report):
    """Recheck reciprocal ranking and group vetoes for isolated endpoints only."""
    proposals, audit = propose(groups, evaluations, state, guard, stores, events, threshold, margin)
    report.update(audit)
    report["accepted"] = []
    if not proposals:
        return []
    candidates = {
        pair: dict(evaluations[pair], status="eligible", variant_unknown=[], second_pass=True)
        for pair in proposals
    }
    winners, _ = select_mutual_pairs(
        build_rankings(candidates, stores), candidates, candidates, stores, Counter(), *rank_args
    )
    taken = {pid for group in groups for pid in group}
    added = []
    for pair in sorted(winners):
        old = evaluations[pair]
        if old["status"] != "variant_unresolved" or old["hard"] or taken.intersection(pair):
            continue
        evaluations[pair] = candidates[pair]
        try:
            accepted = valid_group(set(pair))
        finally:
            evaluations[pair] = old
        if not accepted:
            continue
        evaluations[pair] = candidates[pair]
        mutual.add(pair)
        ambiguous.difference_update(pair)
        taken.update(pair)
        added.append(set(pair))
        report["accepted"].append(pair)
        stats["variant_unresolved"] -= 1
        stats["variant_ranking_unresolved"] -= len(pair)
        stats["eligible"] += 1
    stats["mutual_best_pairs"] = len(mutual)
    return added
