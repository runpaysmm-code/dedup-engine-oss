"""Run-local, corroborated structured-reference fallback for missing Brand."""
from collections import defaultdict
from types import MappingProxyType
from .brand_evidence import slug
from .previous.adaptive_brand_model import tok, find


class ReferenceFallback:
    def __init__(self, adapted, baseline, *, min_support=2):
        if min_support < 2:
            raise ValueError("At least two references are required")
        blocked=set()
        observations=[]
        spellings=defaultdict(set)
        for (row,fields),decision in zip(adapted,baseline,strict=True):
            cat,store=row["category"],row["store"]
            if fields["brand"][1] or decision["brand_status"]=="BRAND_CONFLICT":
                blocked.update((cat,tok(v)) for v in fields["brand_values"])
                continue
            brand=fields["brand"][0]
            if not brand or decision["brand_status"]!="BRAND_CONFIRMED" or cat is None or store is None:
                continue
            b=tok(brand)
            if not b or not any(ch.isalpha() for w in b for ch in w):
                continue
            t,u=tok(row["title"]),slug(row)
            th,uh=find(t,b),find(u,b)
            if len(th)!=1 or len(uh)!=1 or th[0]+len(b)>=len(t) or uh[0]+len(b)>=len(u):
                continue
            spellings[cat,b].add(brand)
            observations.append((cat,store,b,t[:th[0]],u[:uh[0]],t[th[0]+len(b):]))
        blocked.update(k for k,v in spellings.items() if len(v)!=1)
        stores,contexts,prefixes=defaultdict(set),defaultdict(set),defaultdict(set)
        for cat,store,b,tp,up,context in observations:
            if (cat,b) in blocked:
                continue
            stores[cat,b].add(store)
            contexts[cat,b].add(context)
            prefixes[cat,store,tp,up].add(b)
        self.brands=MappingProxyType({k:next(iter(spellings[k])) for k,v in stores.items()
                                      if len(v)>=min_support and len(contexts[k])>=min_support})
        self.prefixes=MappingProxyType({k:frozenset(v) for k,v in prefixes.items() if len(v)>=min_support})
        self.blocked=frozenset(blocked)

    def propose(self,row,fields,decision):
        if fields["brand"][0] or fields["brand"][1] or decision["brand_status"] not in {"NO_BRAND","BRAND_CANDIDATE"}:
            return None,"existing_identity_or_conflict"
        t,u=tok(row["title"]),slug(row)
        cat,store=row["category"],row["store"]
        options=set()
        # Include unqualified slot occupants in ambiguity checks so a shorter
        # known reference cannot silently win over a competing longer one.
        for (c,s,tp,up),occupants in self.prefixes.items():
            if (c,s)!=(cat,store) or t[:len(tp)]!=tp or u[:len(up)]!=up:
                continue
            for b in occupants:
                if (t[len(tp):len(tp)+len(b)]==b and u[len(up):len(up)+len(b)]==b
                    and len(t)>len(tp)+len(b) and len(u)>len(up)+len(b)
                    and len(find(t,b))==len(find(u,b))==1):
                    options.add(b)
        if len(options)!=1:
            return None,"ambiguous_reference" if options else "no_reference_match"
        b=next(iter(options))
        brand=self.brands.get((cat,b))
        if not brand:
            return None,"insufficient_reference"
        previous=tok(decision["brand_candidate"] or "")
        if previous and b[:len(previous)]!=previous:
            return None,"competing_candidate"
        return brand,"structured_reference_fallback"

