"""Current-job adaptive family evidence. No score changes or automatic corrections."""
from collections import defaultdict, Counter
from itertools import combinations

def collect_profiles(raw, signatures, categories, stores):
    """Group original whole observations; missing evidence is not conflict."""
    families=defaultdict(list)
    for pid,s in signatures.items():
        if s.get("known") and s.get("anchor"):
            families[(categories[pid],tuple(s["anchor"]))].append(pid)
    output={}
    for family,ids in families.items():
        by_store=defaultdict(set)
        for pid in ids:by_store[stores[pid]].add(pid)
        if len(by_store)<2:continue
        fields=set().union(*(raw.get(pid,{}) for pid in ids))
        for f in sorted(fields):
            coverage={}
            for store,pids in by_store.items():
                vals=defaultdict(set)
                for pid in pids:
                    vs=raw.get(pid,{}).get(f,set())
                    if vs:vals[tuple(sorted(vs))].add(pid)
                if vals:coverage[store]=dict(values={v:sorted(ps) for v,ps in vals.items()},observed=sum(map(len,vals.values())),total=len(pids))
            # Need at least two observed products per store. Missing data is not disagreement.
            qualified={k:v for k,v in coverage.items() if v["observed"]>=2}
            if len(qualified)<2:continue
            vv=[set(v["values"]) for v in qualified.values()]
            if any(len(x)>1 for x in vv):
                classification="observed_variable"
            elif len(set.union(*vv))==1:
                classification="observed_constant"
            else:
                classification="cross_store_disagreement"
            output[family,f]=dict(classification=classification,stores=coverage,qualified_stores=sorted(qualified))
    return output


def evidence(stores, group_of, excluded=()):
    excluded=set(excluded)
    store_values=defaultdict(lambda:defaultdict(set))
    group_values=defaultdict(set)
    for store,info in stores.items():
        for value,ids in info["values"].items():
            for pid in ids:
                g=group_of[pid]
                if g in excluded: continue
                store_values[store][value].add(g)
                group_values[g].add(value)
    support=defaultdict(lambda:defaultdict(set))
    for s,vs in store_values.items():
        for v,gs in vs.items(): support[v][s].update(gs)
    qualified={s for s,vs in store_values.items() if len(set().union(*vs.values()))>=2}
    return store_values,group_values,support,qualified

def classify(stores, group_of):
    sv,gv,support,qualified=evidence(stores,group_of)
    conflicts={g for g,vs in gv.items() if len(vs)>1}
    # Conflicted canonical groups do not vote for any value in variation evidence.
    clean={v:{s:gs-conflicts for s,gs in by.items() if gs-conflicts} for v,by in support.items()}
    value_stats={}
    for v,by in clean.items():
        gs=set().union(*by.values()) if by else set()
        repeated_stores={s for s,ids in by.items() if len(ids)>=2}
        if len(by)>=2 and len(gs)>=2: label="cross_store_supported"
        elif repeated_stores: label="single_store_repeated"
        elif len(gs)==1 and len(by)==1: label="isolated"
        else: label="insufficient_or_conflicting"
        value_stats[v]=dict(label=label,groups=sorted(gs),stores=sorted(by),repeated_stores=sorted(repeated_stores))
    supported_pairs=[]
    probable_pairs=[]
    for s,vs in sv.items():
        for a,b in combinations(vs,2):
            aa=clean[a].get(s,set());bb=clean[b].get(s,set())
            if len(aa)>=2 and len(bb)>=2: probable_pairs.append((s,a,b))
    for s,t in combinations(sorted(qualified),2):
        shared=[v for v,by in clean.items() if by.get(s) and by.get(t)]
        if len(shared)>=2: supported_pairs.append((s,t))
    if len(qualified)<2: label="insufficient_evidence"
    elif conflicts: label="within_canonical_disagreement"
    elif len(support)==1: label="supported_constant"
    elif supported_pairs: label="supported_variation"
    elif probable_pairs: label="probable_variation"
    elif any(v["label"]=="isolated" for v in value_stats.values()) and any(v["label"] in ("cross_store_supported","single_store_repeated") for v in value_stats.values()):
        label="possible_outlier"
    else: label="unresolved_variation"
    return dict(classification=label,values=value_stats,conflict_groups=sorted(conflicts),
                qualified_stores=sorted(qualified),probable_pairs=probable_pairs,supported_pairs=supported_pairs)

def classify_profiles(rows,canonical_products):
    group_of={p:min(c["members"]) for c in canonical_products for p in c["members"]}
    if sum(len(c['members']) for c in canonical_products) != len(group_of):
        raise ValueError('Duplicate canonical member')
    results={k:dict(classify(r["stores"],group_of),previous=r["classification"]) for k,r in rows.items()}
    return dict(counts=dict(Counter(r["classification"] for r in results.values())),rows=results)
