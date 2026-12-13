"""T9.2: global facet recovery; never change dedup identity or source attributes."""
from collections import defaultdict
from dedup_engine.learning.hierarchical_values import safe_text

class GlobalRecovery:
    def __init__(self,hierarchy,raw,stores,canonicals,threshold=.84,margin=.04):
        self._prototype_cache={}
        self.h=hierarchy
        self.raw=raw
        self.stores=stores
        self.threshold=threshold
        self.margin=margin
        self.members={p:tuple(c["members"]) for c in canonicals for p in c["members"]}

    def peer(self,p,d,g):
        # A pre-existing accepted canonical group, never a newly proposed match.
        peers=[q for q in self.members.get(p,()) if q!=p and self.stores[q]!=self.stores[p]]
        observed={q:tuple(sorted(self.raw.get(q,{}).get(g,set()))) for q in peers}
        values={v for vs in observed.values() for v in vs}
        if len(values)==1 and all(len(vs)<=1 for vs in observed.values()):
            return dict(value=next(iter(values)),method="approved_peer",observations=observed)
        return dict(value=None,method="peer_conflict" if values else "no_peer")

    def prototypes(self,d,g,family):
        key=(d,g,family)
        if key not in self._prototype_cache:
            self._prototype_cache[key]=self._prototypes(d,g,family)
        return self._prototype_cache[key]

    def _prototypes(self,d,g,family):
        s=self.h.learn(d,g,family)
        by=defaultdict(lambda:defaultdict(set))
        for fam,x,y in s["rows"]:by[x][s["root"](y)].add(fam)
        # Ambiguous detailed labels cannot be prototype evidence.
        return {x:(next(iter(v)),frozenset(next(iter(v.values())))) for x,v in by.items() if len(v)==1}

    def semantic(self,d,g,value,family):
        if not safe_text(value):return dict(value=None,method="protected_structure")
        s=self.h.learn(d,g,family)
        pro=self.prototypes(d,g,family)
        if not pro:return dict(value=None,method="no_prototypes")
        ranks=self.h.rank(d,value,tuple(sorted(pro)))
        grouped=defaultdict(list)
        for score,x,*_ in ranks:
            y,families=pro[x];grouped[y].append((float(score),x,families))
        if len(grouped)<2:return dict(value=None,method="no_competing_class")
        ordered=sorted(grouped,key=lambda y:-grouped[y][0][0])
        top,second=ordered[:2]
        best=grouped[top][0][0]
        gap=best-grouped[second][0][0]
        supported=[(sc,x,f) for sc,x,f in grouped[top] if sc>=self.threshold]
        independent={fam for _,_,fs in supported for fam in fs}
        direct=self.h.semantic(g,value,s["targets"])
        evidence=dict(best_class=top,score=best,gap=gap,direct=direct,
                      expressions=[(sc,x,sorted(f)) for sc,x,f in supported],
                      class_scores={y:grouped[y][0][0] for y in ordered})
        # All alternatives compete at the global class level. Require repeated evidence
        # and a second semantic view (direct global rank) rather than forcing a bijection.
        if best>=self.threshold and gap>=self.margin and len(supported)>=2 and len(independent)>=2 and direct[0]==top:
            return dict(value=top,method="semantic_prototypes",**evidence)
        return dict(value=None,method="semantic_abstain",**evidence)
