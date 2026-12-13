"""Two-pass, category-scoped attribute evidence. No feature-name/value vocabulary."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from .previous.adaptive_brand_model import tok, find, shape
from .v2 import key, KEYS, GLOBAL_INVALID_VALUES, scan

@dataclass(frozen=True)
class AttributeEvidence:
    key: str
    tail_models: int
    inside_models: int
    values: frozenset

class SpecificationSnapshot:
    def __init__(self, reference, *, min_models=2):
        stats=defaultdict(lambda: {'tail':set(),'inside':set(),'values':set()})
        invalid={key(v) for v in GLOBAL_INVALID_VALUES}
        for row in reference:
            mfield=scan(row,'model'); bfield=scan(row,'brand')
            if mfield['conflict'] or bfield['conflict'] or not mfield['value']: continue
            t=tok(row['title']); m=tok(mfield['value']); hits=find(t,m)
            if len(hits)!=1: continue
            end=hits[0]+len(m)
            for k,v in row['attrs'].items():
                nk=key(k)
                if nk in KEYS['model']|KEYS['brand'] or not isinstance(v,str) or key(v) in invalid: continue
                p=tok(v)
                if not p: continue
                s=stats[nk]
                if find(m,p): s['inside'].add(m)
                if any(i>=end for i in find(t,p)):
                    s['tail'].add(m);s['values'].add(p)
        self.evidence=tuple(AttributeEvidence(k,len(s['tail']),len(s['inside']),frozenset(s['values'])) for k,s in sorted(stats.items()) if s['tail'] or s['inside'])
        self.roles=MappingProxyType({s.key:s for s in self.evidence if s.tail_models>=min_models and s.inside_models==0})
        self.values=frozenset(v for s in self.roles.values() for v in s.values)
        index=defaultdict(set)
        for v in self.values:index[v[0]].add(v)
        self.index=MappingProxyType({k:tuple(sorted(v,key=lambda x:(-len(x),x))) for k,v in index.items()})
    def boundary(self,t,i,b,attrs,base):
        # Full value match only; row-specific values may be previously unseen.
        local={tok(v) for k,v in attrs.items() if key(k) in self.roles and isinstance(v,str) and tok(v)}
        matches=[p for p in local|set(self.index.get(t[i],())) if t[i:i+len(p)]==p]
        if not matches:return None
        p=min(matches,key=lambda x:(-len(x),x))
        if p[0] in base.protected.get(b,()) or shape(p) in base.model_patterns:
            return 'ambiguous_learned_boundary'
        return 'adaptive_attribute_boundary'
    def audit(self):
        return [{'key':s.key,'tail_models':s.tail_models,'inside_models':s.inside_models,'accepted':s.key in self.roles,'values':[' '.join(v) for v in sorted(s.values)]} for s in self.evidence]
