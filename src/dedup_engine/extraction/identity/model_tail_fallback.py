"""Conservative Brand-aligned Model tail fallback; diagnostic only."""
from collections import defaultdict
from types import MappingProxyType
from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok, find
from dedup_engine.extraction.identity.v2 import KEYS, key, GLOBAL_INVALID_VALUES
from dedup_engine.extraction.identity.numeric_model_boundary import observations

INVALID = frozenset(key(x) for x in GLOBAL_INVALID_VALUES)


def spans(row):
    title = tok(row["title"])
    for name, value in row["attrs"].items():
        field = key(name)
        if field in KEYS["brand"] | KEYS["model"] or not isinstance(value,str) or key(value) in INVALID:
            continue
        phrase = tok(value)
        if phrase:
            for start in find(title,phrase):
                yield start,start+len(phrase),("field",field)
    for start,end,pattern in observations(row,training=True):
        yield start,end,("quantity",pattern)


def scope(row):
    return row.get("category"),row.get("store")


def aligned(row, fields, obs, brand):
    if not brand or fields["brand"][1] or fields["model"][1] or None in scope(row):
        return None
    if obs["brand_status"] == "BRAND_CONFLICT":
        return None
    previous = obs.get("brand") or obs.get("brand_candidate") or fields["brand"][0]
    if previous and tok(previous) != tok(brand):
        return None
    title, bt = tok(row["title"]),tok(brand)
    hits=find(title,bt)
    if len(hits)!=1:
        return None
    return title,hits[0]+len(bt),bt


class ModelTailSnapshot:
    """Frozen field-role and quantity-pattern support from direct Model anchors."""
    def __init__(self, adapted, observations, cascade, min_models=2):
        if min_models<2:
            raise ValueError("Require independent Model anchors")
        first,tail,inside,protected=defaultdict(set),defaultdict(set),defaultdict(set),defaultdict(set)
        for (row,fields),obs,decision in zip(adapted,observations,cascade,strict=True):
            brand=decision["brand_candidate"]
            start=aligned(row,fields,obs,brand)
            model=tok(fields["model"][0] or "")
            if start is None or not model:
                continue
            title,pos,bt=start
            if find(title,model)!=[pos]:
                continue
            end=pos+len(model)
            protected[row["category"],bt].add(model)
            sc=scope(row)
            for a,b,role in set(spans(row)):
                k=(sc,role)
                if a<end and b>pos:
                    inside[k].add(model)
                elif a>=end:
                    tail[k].add(model)
                    if a==end:
                        first[k].add(model)
        self.first=MappingProxyType({k:frozenset(v) for k,v in first.items() if k not in inside and len(v)>=min_models})
        self.tail=MappingProxyType({k:frozenset(v) for k,v in tail.items() if k not in inside and len(v)>=min_models})
        self.protected=MappingProxyType({k:frozenset(v) for k,v in protected.items()})
        self.min_models=min_models

    def propose(self,row,fields,obs,brand):
        # Never replace an original Model or bypass a contradictory identity.
        start=aligned(row,fields,obs,brand)
        if start is None or fields["model"][0]:
            return None,"fallback_identity_unresolved"
        title,pos,bt=start
        sc=scope(row)
        parts=set(spans(row))
        for cut in sorted({a for a,b,role in parts if a>pos and (sc,role) in self.first}):
            model=title[pos:cut]
            if not model or not any(any(c.isalnum() for c in t) for t in model):
                continue
            if any(len(m)>len(model) and title[pos:pos+len(m)]==m
                   for m in self.protected.get((row["category"],bt),())):
                continue
            if not any(a==cut and len(self.first.get((sc,role),())-{model})>=self.min_models
                       for a,b,role in parts if (sc,role) in self.first):
                continue
            # Every trailing token must be covered by independently learned
            # attribute roles; a partial suffix is not a clean Model boundary.
            reachable={cut}
            for i in range(cut,len(title)):
                if i not in reachable:
                    continue
                for a,b,role in parts:
                    if a==i and (sc,role) in self.tail and len(self.tail[sc,role]-{model})>=self.min_models:
                        reachable.add(b)
            if len(title) in reachable:
                return " ".join(model),"learned_attribute_tail_boundary"
        return None,"no_supported_complete_model_tail"
