import re
from collections import defaultdict

from dedup_engine.config.matching import (
    IDF_THRESHOLD,
    JINA_MARGIN,
    JINA_THRESHOLD,
    MIN_MATCH_RATIO,
)
from dedup_engine.extraction.segmentation import normalized_tokens, value_tokens
from dedup_engine.learning.value_similarity import is_text_value
from dedup_engine.matching.variant_competitor import shared_quantities


def build_variant_postprocessor(e, baseline, numeric_guard):
    """Opt-in V1.2 variant evidence, evaluated after current numeric guards.

    All observations and memoization belong to the current job. Baseline is
    the first matching pass of this job, never a historical report.
    Return a pair postprocessor and its job-local audit.
    """
    memo = {}
    audit = []

    def event(kind, **kw):
        audit.append(dict(kind=kind, **kw))

    def rank(f, q, vs):
        return e.rank_values(f, q, set(vs))

    def pass_rank(r):
        return len(r) >= 2 and r[0][0] >= JINA_THRESHOLD and r[0][0] - r[1][0] >= JINA_MARGIN

    def model_tail(pid, allow_alias=False):
        st = e.variant_state
        d = st["original"]
        t = d["tails"].get(pid)
        if t and st["signatures"].get(pid, {}).get("known"):
            return t
        if not allow_alias:
            return None
        key = ("tail", pid)
        if key in memo:
            return memo[key]
        ts = normalized_tokens(e.products[pid]["title"])
        anchors = defaultdict(set)
        for p, s in st["signatures"].items():
            if (
                s.get("known")
                and s.get("raw_confirmed")
                and e.categories[p] == e.categories[pid]
                and e.stores[p] != e.stores[pid]
            ):
                anchors[s["anchor"]].add(p)
        options = []
        for anchor, support in anchors.items():
            if len(anchor) < 2 or len(support) < 2:
                continue
            for i in range(len(ts) - len(anchor)):
                chunk = ts[i : i + len(anchor) + 1]
                for j in range(1, len(chunk) - 1):
                    if len(chunk[j]) != 1 or not chunk[j].isalpha():
                        continue
                    if chunk[:j] + chunk[j + 1 :] != anchor:
                        continue
                    suffix = ts[i + len(chunk) :]
                    if not suffix or not re.search(r"\d", suffix[0]):
                        continue
                    nums = tuple(t for t in suffix if re.search(r"\d", t))
                    pos = max(k for k, t in enumerate(suffix) if re.search(r"\d", t))
                    rem = list(suffix[pos + 1 :])
                    if rem and rem[0] in e.title_units:
                        rem = rem[1:]
                    if not rem or len(rem) > 4 or not all(t.isalpha() for t in rem):
                        continue
                    options.append(
                        dict(
                            anchor=anchor,
                            fragment=" ".join(rem),
                            numeric_signature=nums,
                            alias=True,
                            support=sorted(support),
                            inserted=chunk[j],
                        )
                    )
        unique = {(x["anchor"], x["fragment"]): x for x in options}
        result = next(iter(unique.values())) if len(unique) == 1 else None
        memo[key] = result
        if result:
            event("model_alias_proposal", pid=pid, proposal=result)
        return result

    def token_proposal(f, fragment, family):
        key = ("token", f, fragment, family)
        if key in memo:
            return memo[key]
        st = e.variant_state
        d = st["original"]
        targets = d["global_values"].get(f, set()) | {
            v for (ff, fa), vs in st["family_values"].items() if ff == f for v in vs
        }
        if len(targets) < 2:
            return None
        forms = {fragment, *e.segment_fragment(f, fragment)}
        queries = set(forms)
        for form in forms:
            tt = value_tokens(form)
            for n in range(1, len(tt)):
                for i in range(len(tt) - n + 1):
                    queries.add(" ".join(tt[i : i + n]))
        all_ranks = {q: rank(f, q, targets) for q in sorted(queries)}
        strong = {q: r[0][1] for q, r in all_ranks.items() if pass_rank(r)}
        distinct = set(strong.values())
        result = next(iter(distinct)) if len(distinct) == 1 else None
        memo[key] = result
        event(
            "token_semantic",
            filter=f,
            fragment=fragment,
            family=family,
            ranks=all_ranks,
            strong=strong,
            proposal=result,
        )
        return result

    def local_detail(f, tail, source, target):
        st = e.variant_state
        d = st["original"]
        fam = tail["anchor"]
        frag = tail["fragment"]
        key = ("local", f, source, e.stores[target])
        if key in memo:
            return memo[key]
        raw = st["raw"]
        peers = [
            pid
            for pid, s in st["signatures"].items()
            if s.get("known") and s["anchor"] == fam and e.stores[pid] == e.stores[target]
        ]
        local = {v for pid in peers for v in raw.get(pid, {}).get(f, set()) if is_text_value(v)}
        glob = set(d["global_values"].get(f, set())) | local
        gr = rank(f, frag, glob)
        lr = rank(f, frag, local)
        result = None
        reason = "local_threshold_or_margin"
        rev = []
        if pass_rank(lr) and gr:
            score, value, _ = lr[0]
            gscore = next((z[0] for z in gr if z[1] == value), 0)
            reason = "global_disagreement"
            if gr[0][0] - gscore <= JINA_MARGIN:
                source_frags = {
                    t["fragment"]
                    for pid, t in d["tails"].items()
                    if e.categories[pid] == f[0] and e.stores[pid] == e.stores[source]
                }
                source_frags.add(frag)
                rev = rank(f, value, source_frags)
                reason = "reverse_threshold_or_margin"
                if pass_rank(rev) and rev[0][1] == frag:
                    result = value
                    reason = "accepted"
        memo[key] = result
        event(
            "local_detail",
            filter=f,
            source=source,
            family=fam,
            fragment=frag,
            global_rank=gr,
            local_rank=lr,
            reverse_rank=rev,
            proposal=result,
            reason=reason,
        )
        return result

    def hierarchy_parent(detail, general, val, fam):
        st = e.variant_state
        obs = st["hierarchy"].get((detail, general, val), {})
        if len(obs) != 1:
            return None
        parent, support = next(iter(obs.items()))
        if len({f for f, p in support if f != fam}) < 2:
            return None
        return parent

    def compatible_general(a, b):
        x = set(value_tokens(a))
        y = set(value_tokens(b))
        return a == b or (bool(x) and bool(y) and (x <= y or y <= x))

    def post(a, b, r):
        if e.categories[a] != e.categories[b] or e.stores[a] == e.stores[b]:
            return r
        if r.get("status") != "variant_unresolved" or r.get("hard"):
            return r
        st = e.variant_state
        if not st:
            return r
        rel = st["relations"]
        general = {g for _, g in rel}
        detail = {f for f, _ in rel}
        unknown = r.get("variant_unknown", [])
        for source, target in ((a, b), (b, a)):
            ta = model_tail(source, True)
            tb = model_tail(target, False)
            if not ta or not tb or ta["anchor"] != tb["anchor"]:
                continue
            fam = ta["anchor"]
            matched_fields = {f for f, vs, pts in r.get("matched", []) if pts > 0}
            if not shared_quantities(source, target, r, numeric_guard, st):
                continue
            if len(matched_fields) < 5:
                continue
            proposals = {}
            for f, g in sorted(rel):
                if f[0] != e.categories[source]:
                    continue
                if not st["raw"].get(source, {}).get(g):
                    p = token_proposal(g, ta["fragment"], fam)
                    if p:
                        proposals[g] = p
                if not st["raw"].get(source, {}).get(f):
                    p = local_detail(f, ta, source, target)
                    if p:
                        proposals[f] = p
                        pg = hierarchy_parent(f, g, p, fam)
                        if pg:
                            if g in proposals and not compatible_general(proposals[g], pg):
                                proposals.pop(f, None)
                                continue
                            proposals[g] = pg
            if not ta.get("alias"):
                for g in general:
                    target_vals = st["raw"].get(target, {}).get(g, set())
                    if g not in proposals or len(target_vals) != 1:
                        continue
                    actual = next(iter(target_vals))
                    proposed = proposals[g]
                    if compatible_general(proposed, actual):
                        continue
                    family_values = st["family_values"].get((g, fam), set())
                    if not {actual, proposed} <= family_values:
                        continue
                    event(
                        "competitor_review",
                        pair=(a, b),
                        source=source,
                        filter=g,
                        proposal=proposed,
                        target=actual,
                    )
                    return dict(r, status="variant_contrast_review")
            if r.get("ratio", 0) < MIN_MATCH_RATIO or r.get("score", 0) < IDF_THRESHOLD:
                continue
            resolved = []
            for item in unknown:
                f, left, right, reason = item
                missing = (
                    a if not left and len(right) == 1 else b if not right and len(left) == 1 else None
                )
                target_val = right if missing == a else left
                if reason != "missing_variant_evidence" or missing != source or len(target_val) != 1:
                    break
                if proposals.get(f) != target_val[0]:
                    break
                if st["raw"].get(target, {}).get(f, set()) != {target_val[0]}:
                    break
                resolved.append(f)
            if len(resolved) == len(unknown) and any(f in detail for f in resolved):
                event(
                    "variant_recovery",
                    pair=(a, b),
                    source=source,
                    target=target,
                    fragment=ta["fragment"],
                    resolved_fields=tuple(resolved),
                    proposals=proposals,
                    soft=r.get("soft"),
                    model_alias=ta.get("alias", False),
                )
                return dict(r, status="eligible", variant_unknown=[])
        for source, target in ((a, b), (b, a)):
            ta = model_tail(source, True)
            tb = model_tail(target, False)
            if not ta or not tb or ta["anchor"] != tb["anchor"]:
                continue
            if not shared_quantities(source, target, r, numeric_guard, st):
                continue
            fam = ta["anchor"]
            for f, g in sorted(st["relations"]):
                if f[0] != e.categories[source] or st["raw"].get(source, {}).get(f):
                    continue
                actuals = st["raw"].get(target, {}).get(f, set())
                if len(actuals) != 1:
                    continue
                actual = next(iter(actuals))
                p = local_detail(f, ta, source, target)
                if not p or p == actual:
                    continue
                parent = hierarchy_parent(f, g, p, fam)
                if not parent:
                    continue
                support = []
                for pid, sig in st["signatures"].items():
                    if not sig.get("known") or sig["anchor"] != fam or e.stores[pid] != e.stores[target]:
                        continue
                    if st["raw"].get(pid, {}).get(f, set()) != {p} or st["raw"].get(pid, {}).get(
                        g, set()
                    ) != {parent}:
                        continue
                    z = baseline["pair_results"].get(tuple(sorted((source, pid))), {})
                    if (
                        z.get("status") not in {"eligible", "variant_unresolved"}
                        or z.get("hard")
                        or z.get("ratio", 0) < MIN_MATCH_RATIO
                    ):
                        continue
                    nums = [
                        ff
                        for ff in st["original"]["filters"]
                        if ff[0] == f[0] and ff not in {q for rel in st["relations"] for q in rel}
                    ]
                    if not nums or not all(
                        st["raw"].get(pid, {}).get(ff)
                        and st["raw"].get(pid, {}).get(ff) == st["raw"].get(target, {}).get(ff)
                        for ff in nums
                    ):
                        continue
                    support.append(pid)
                if not support:
                    continue
                event(
                    "detailed_competitor_review",
                    pair=(a, b),
                    source=source,
                    filter=f,
                    proposal=p,
                    target=actual,
                    support=support,
                )
                return dict(r, status="variant_contrast_review")
        return r

    return post, audit
