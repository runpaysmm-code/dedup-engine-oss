"""Review unresolved competitors using validated current-job variant contrasts."""
from collections import defaultdict
from dedup_engine.learning.hierarchical_values import safe_text,tokens


def shared_quantities(a, b, result, guard, state):
    """Return unique, agreed numeric values in independently learned variant roles."""
    matched = {f for f, _, points in result.get("matched", ()) if points > 0}
    found = {}
    for field in matched:
        left = guard.fields.get(a, {}).get(field, ())
        right = guard.fields.get(b, {}).get(field, ())
        if len(left) != 1 or len(right) != 1:
            continue
        (left_key, value), = left
        (right_key, other), = right
        if value != other:
            continue
        if field in state["original"]["filters"] or any(
            (guard.products[i]["category_id"], guard.products[i]["store_id"], key) in guard.roles
            for i, key in ((a, left_key), (b, right_key))
        ):
            found[field] = value
    return found


def apply_competitor_contrast(evaluations, events, state, stores, categories, numeric_guard):
    """Keep existing score and hard vetoes; exclude only proven contrasts.

    No rank winner, canonical output or historical label is used as evidence.
    All witnesses are eligible before ranking. A competitor must share the
    witness's explicit family and exact direct numeric variant evidence.
    """
    raw,signatures=state["raw"],state["signatures"]
    relations=state["relations"]
    witnesses=defaultdict(list)
    def anchor(p):
        s=signatures.get(p,{})
        return tuple(s["anchor"]) if s.get("known") and s.get("raw_confirmed") and s.get("anchor") else None
    def disjoint(a,b):
        return safe_text(a) and safe_text(b) and not set(tokens(a)) & set(tokens(b))
    for ev in events:
        if ev.get("kind")!="variant_recovery":
            continue
        p,q=ev.get("source"),ev.get("target")
        if p is None or q is None or p==q or stores[p]==stores[q] or categories[p]!=categories[q]:
            continue
        pair=tuple(sorted((p,q)))
        r=evaluations.get(pair,{})
        if r.get("status")!="eligible" or r.get("hard") or r.get("variant_unknown"):
            continue
        fam=anchor(q)
        quantities=shared_quantities(p, q, r, numeric_guard, state)
        if not fam or not quantities or not safe_text(ev.get("fragment")):
            continue
        for d,g in relations:
            if d[0]!=categories[p] or g[0]!=categories[p] or not {d,g}<=set(ev.get("resolved_fields",())):
                continue
            detail,base=ev["proposals"].get(d),ev["proposals"].get(g)
            if not safe_text(detail) or not safe_text(base):
                continue
            if raw.get(p,{}).get(d) or raw.get(p,{}).get(g):
                continue
            if raw.get(q,{}).get(d)!={detail} or raw.get(q,{}).get(g)!={base}:
                continue
            witnesses[p,stores[q],d,g].append((q,fam,detail,base,quantities))
    changes={}
    for (a,b),r in evaluations.items():
        if r.get("status")!="variant_unresolved" or r.get("hard"):
            continue
        for p,q in ((a,b),(b,a)):
            if stores[p]==stores[q] or categories[p]!=categories[q]:
                continue
            fam=anchor(q)
            if not fam:
                continue
            quantities=shared_quantities(p, q, r, numeric_guard, state)
            if not quantities:
                continue
            for d,g in relations:
                refs=witnesses.get((p,stores[q],d,g),())
                if len({(f,x,y) for _,f,x,y,_ in refs})!=1:
                    continue
                if any(raw.get(p,{}).get(f) for f in (d,g)):
                    continue
                qd,qg=raw.get(q,{}).get(d,set()),raw.get(q,{}).get(g,set())
                if len(qd)!=1 or len(qg)!=1:
                    continue
                # Both fields must be unresolved due to missing source evidence;
                # do not reinterpret other conflict types.
                missing=set()
                for f,left,right,reason in r.get("variant_unknown",()):
                    own,other=(left,right) if p==a else (right,left)
                    if reason=="missing_variant_evidence" and not own and len(other)==1 and set(other)==raw.get(q,{}).get(f,set()):
                        missing.add(f)
                if not {d,g}<=missing:
                    continue
                supporting=[]
                for witness,rf,detail,base,numeric in refs:
                    if (witness!=q and rf==fam and disjoint(detail,next(iter(qd)))
                            and disjoint(base,next(iter(qg)))
                            and any(f in quantities and quantities[f]==v for f,v in numeric.items())):
                        supporting.append(witness)
                if supporting:
                    changes[a,b]=dict(source=p,competitor=q,fields=(d,g),witnesses=tuple(sorted(set(supporting))))
    return changes
