"""Reuse current-job validated field equivalence, never merge decisions."""
from collections import defaultdict
from types import MappingProxyType
from dedup_engine.learning.hierarchical_values import safe_text, tokens


class VariantFacetEvidence:
    def __init__(self,events,raw,categories,stores,relations):
        proposals=defaultdict(set)
        for event in events:
            if event.get("kind")!="variant_recovery":
                continue
            source,target=event.get("source"),event.get("target")
            if source is None or target is None or source==target:
                continue
            if stores[source]==stores[target] or categories[source]!=categories[target]:
                continue
            if set(event.get("pair",()))!={source,target}:
                continue
            fragment=event.get("fragment")
            if not safe_text(fragment):
                continue
            values=event.get("proposals",{})
            resolved=set(event.get("resolved_fields",()))
            for d,g in relations:
                if d[0]!=categories[source] or g[0]!=categories[source]:
                    continue
                if not {d,g}<=resolved:
                    continue
                detail,global_value=values.get(d),values.get(g)
                if not safe_text(detail) or not safe_text(global_value):
                    continue
                a,b=raw.get(source,{}),raw.get(target,{})
                if a.get(d) or a.get(g) or b.get(d)!={detail} or b.get(g)!={global_value}:
                    continue
                proposals[source,d,g].add((tokens(fragment),detail,global_value))
        self.proposals=MappingProxyType({k:frozenset(v) for k,v in proposals.items()})

    def propose(self,p,d,g,fragment):
        if not safe_text(fragment):
            return None
        values=self.proposals.get((p,d,g),())
        # Same validated detailed value, not merely the same base class.
        if len(values)!=1:
            return None
        witness,_,value=next(iter(values))
        return value if witness==tokens(fragment) else None
