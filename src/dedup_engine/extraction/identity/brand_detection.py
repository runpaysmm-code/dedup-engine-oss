"""Isolated experimental detector. No AI calls and no merge authorization."""
from collections import defaultdict
from dataclasses import dataclass, asdict
from .previous.adaptive_brand_model import (AdaptiveExtractor, tok, norm, find, value, label, BRAND_KEYS)


def structured(row):
    values = {tok(v) for k,v in row['attrs'].items() if norm(k) in BRAND_KEYS and isinstance(v,str) and bool(tok(v))}
    return (next(iter(values)) if len(values)==1 else (), len(values)>1)

@dataclass
class Brand:
    brand: str | None = None
    candidate: str | None = None
    status: str = 'NO_BRAND'
    source: str = 'none'
    support_models: int = 0
    hard_guard: bool = False
    reason: str = ''

class BrandDetector:
    def __init__(self, train, batch=()):
        self.base = AdaptiveExtractor([r for r in train if label(r)], train)
        self.prefixes = self.base.generic - {()}
        self.model_words = set().union(*self.base.protected.values()) if self.base.protected else set()
        self.anchor_support=defaultdict(set)
        for r in batch:
            if self.known(r): continue
            c=self.anchor(r)
            if c:self.anchor_support[c].add(label(r))

    def prefix(self,t):
        return max((p for p in self.prefixes if t[:len(p)]==p),key=len,default=())

    def safe(self,c):
        return bool(c and len(c)<=3 and all(x.isalpha() and len(x)>=2 and x not in self.model_words for x in c))

    def known(self,row):
        t=tok(row['title']); attrs=row['attrs']; b,conflict=structured(row)
        if conflict:return Brand(status='BRAND_CONFLICT',reason='multiple_structured_brands')
        if b:return Brand(' '.join(b),status='BRAND_CONFIRMED',source='attribute',hard_guard=True)
        b,_,source=self.base.locate_brand(t,{k:v for k,v in attrs.items() if norm(k) not in BRAND_KEYS})
        if b:return Brand(' '.join(b),status='BRAND_INFERRED',source=source,reason='learned_title_or_family')
        if source=='ambiguous_brand':return Brand(status='BRAND_CONFLICT',reason=source)
        return None

    def anchor(self,row):
        t=tok(row['title']); p=self.prefix(t); m=label(row); hits=find(t,m)
        if not p or len(hits)!=1 or hits[0]<=len(p):return ()
        c=t[len(p):hits[0]]
        return c if self.safe(c) else ()

    def extract(self,row,discover=True):
        known=self.known(row)
        if known:return known
        if not discover:return Brand(reason='known_lookup_miss')
        t=tok(row['title']);p=self.prefix(t);rest=t[len(p):]
        if not p or not rest:return Brand(reason='no_learned_category_prefix')
        c=self.anchor(row)
        if c:
            s=len(self.anchor_support.get(c, ())); name=' '.join(c)
            if s>=2:return Brand(name,status='BRAND_DISCOVERED',source='structured_model_boundary_batch',support_models=s,reason='at_least_two_distinct_model_values')
            return Brand(candidate=name,status='BRAND_CANDIDATE',source='structured_model_boundary',support_models=s,reason='single_model_not_enough_to_confirm')
        supported=[(c,len(ms)) for c,ms in self.anchor_support.items() if len(ms)>=2 and rest[:len(c)]==c]
        if len(supported)==1:
            c,s=supported[0]
            return Brand(' '.join(c),status='BRAND_DISCOVERED',source='batch_brand_slot',support_models=s,reason='propagated_from_distinct_model_boundaries')
        if len(supported)>1:return Brand(status='BRAND_CONFLICT',reason='multiple_batch_brands')
        c=rest[:1]
        if not self.safe(c):return Brand(reason='first_token_is_spec_or_known_model_token')
        return Brand(candidate=' '.join(c),status='BRAND_CANDIDATE',source='learned_prefix_position',reason='unverified_brand_slot')
