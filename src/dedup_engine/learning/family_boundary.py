"""Provisional family boundaries for evidence isolation only."""
from collections import defaultdict
import re
import unicodedata
from urllib.parse import urlsplit, unquote
def tokens(text):
    return tuple(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",text).casefold()))

def contains(hay, needle):
    return bool(needle) and any(hay[i:i+len(needle)]==needle for i in range(len(hay)-len(needle)+1))

def suspect_families(products, signatures, categories, vocabulary):
    tails=defaultdict(lambda:defaultdict(list))
    for pid,s in signatures.items():
        if not s.get("known") or not s.get("anchor"):continue
        a=tuple(s["anchor"]); ts=tokens(products[pid]["title"])
        for i in range(len(ts)-len(a)):
            if ts[i:i+len(a)]==a:
                t=ts[i+len(a)]
                if t.isalpha() and t not in vocabulary.get(categories[pid],{}):
                    tails[(categories[pid],a)][t].append(pid)
                break
    return {k:q for k,m in tails.items() if (q:={t:ids for t,ids in m.items()
            if len(ids)>=2 and all(not signatures[p].get("raw_confirmed") for p in ids)})}



def refine(products, signatures, categories, vocabulary, raw, canonical_products):
    group_of={p:min(c["members"]) for c in canonical_products for p in c["members"]}
    members_by_group=defaultdict(set)
    for p,g in group_of.items():members_by_group[g].add(p)
    suspects=suspect_families(products,signatures,categories,vocabulary)
    family_pids=defaultdict(list)
    for p,s in signatures.items():
        if s.get("known") and s.get("anchor"):family_pids[(categories[p],tuple(s["anchor"]))].append(p)
    updated={p:dict(s) for p,s in signatures.items()}
    accepted=[]; held=[]
    for (cat,anchor), tails in sorted(suspects.items()):
        for tail,ids in sorted(tails.items()):
            extension=anchor+(tail,)
            parents=[p for p in family_pids[cat,anchor] if p not in ids and
                     signatures[p].get("raw_confirmed") and
                     not contains(tokens(products[p]["title"]),extension)]
            confirmed=[p for p in ids if contains(tokens(unquote(urlsplit(products[p].get("url_product","")).path)),extension)]
            groups={group_of[p] for p in ids}
            # Existing groups may not be split by a profiling heuristic.
            group_safe=all(members_by_group[g]<=set(ids) for g in groups)
            fields=set.intersection(*(set(raw.get(p,{})) for p in ids)) if ids else set()
            contrasts=[]
            for f in sorted(fields):
                child={tuple(sorted(raw[p][f])) for p in ids}
                pv={tuple(sorted(raw[p][f])) for p in parents if raw.get(p,{}).get(f)}
                if len(child)==1 and len(pv)==1 and child.isdisjoint(pv):
                    contrasts.append(dict(field=f,parent=next(iter(pv)),child=next(iter(child))))
            decision=dict(parent=(cat,anchor),proposed=(cat,extension),ids=sorted(ids),
                          url_confirmed=sorted(confirmed),parent_reference_count=len(parents),
                          distinct_groups=len(groups),contrasts=contrasts)
            if len(groups)>=2 and len(confirmed)==len(ids) and len(parents)>=2 and group_safe and len(contrasts)>=2:
                # Provisional, not a verified family or a change to the dedup engine.
                for p in ids:
                    updated[p].update(anchor=extension,raw_confirmed=False,boundary_provisional=True)
                accepted.append(decision)
            else:held.append(decision)
    return dict(signatures=updated,accepted=accepted,held=held)
