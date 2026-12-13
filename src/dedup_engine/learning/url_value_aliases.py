"""Research: learn URL detail aliases from corroborated raw variant observations.

Only complete title/URL tails are considered. A URL is not a label: repeated
numeric configurations, sibling slot contrasts, direct detail/general fields
and independent target-family evidence are all required.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from types import MappingProxyType
from urllib.parse import unquote, urlsplit
import re

from dedup_engine.catalog.model_reference_review import scalar_attributes
from dedup_engine.extraction.identity.v2 import KEYS, key
from dedup_engine.learning.hierarchical_values import safe_text, tokens
from dedup_engine.learning.exact_family_values import family_key


@dataclass(frozen=True)
class Tail:
    prefix: tuple
    text: tuple
    fields: tuple
    values: tuple
    form: str


def quantity_tail(row):
    """Require a unique pair of literal, same-unit structured quantities."""
    url = row.get("url_product")
    if not isinstance(url, str):
        return None
    try:
        parsed = urlsplit(url)
        path = unquote(parsed.path.rstrip("/").rsplit("/", 1)[-1])
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if not path or not all(c.isalnum() or c in "-_" for c in path):
        return None
    parts = tokens(path)
    quantities = []
    scalar = scalar_attributes(row)
    by_field = defaultdict(set)
    for value, fields in scalar.items():
        for field in fields:
            by_field[field].add(value)
    for value, fields in scalar.items():
        m = re.fullmatch(r"(\d+) ([a-z]+)", value)
        if m and len(fields) == 1 and len(by_field[next(iter(fields))]) == 1:
            quantities.append((m[1], m[2], next(iter(fields))))
    witnesses = set()
    for (a, u, f), (b, v, g) in permutations(quantities, 2):
        if u != v or a == b or f == g:
            continue
        patterns = (
            ("compact", (a+b,)),
            ("separate", (a,b)),
            ("right_unit", (a,b+u)),
            ("right_unit_separate", (a,b,u)),
            ("both_units", (a+u,b+u)),
            ("both_units_separate", (a,u,b,u)),
            ("left_unit_separate", (a,u,b+u)),
            ("left_unit", (a+u,b,u)),
        )
        for form, pat in patterns:
            for i in range(1, len(parts)-len(pat)):
                if parts[i:i+len(pat)] != pat:
                    continue
                tail = parts[i+len(pat):]
                if not safe_text(" ".join(tail)):
                    continue
                witnesses.add(Tail(parts[:i],tail,(f,g),(a+" "+u,b+" "+u),form))
    return next(iter(witnesses)) if len(witnesses)==1 else None


@dataclass(frozen=True)
class Observation:
    offer: int
    group: int
    store: int
    family: tuple
    detail: tuple
    general: str
    tail: Tail


class URLValueAliases:
    """Immutable, current-job-only research snapshot; never modifies matching."""
    def __init__(self, products, raw, signatures, relations, categories, stores,
                 canonical, exact):
        # Use the same duplicate-preserving raw parser as identity projection.
        # Import lazily to avoid unnecessary catalog imports on the active path.
        from dedup_engine.catalog.run_local import _adapt

        self.groups = MappingProxyType({p:c["canonical_id"] for c in canonical for p in c["members"]})
        self.stores = MappingProxyType(dict(stores))
        self.categories = MappingProxyType(dict(categories))
        self.families = MappingProxyType({p:family_key(s) for p,s in signatures.items()})
        self.exact = exact
        relevant_fields=frozenset(f for pair in relations for f in pair)
        self.raw = MappingProxyType({p: MappingProxyType({f:frozenset(vs) for f,vs in attrs.items()
                                                         if f in relevant_fields})
                                     for p,attrs in raw.items()})
        self.titles = MappingProxyType({p:tokens(row.get("title") or "") for p,row in enumerate(products)})
        tails = {p:quantity_tail(_adapt(p,row)[0]) for p,row in enumerate(products)}
        self.tails = MappingProxyType(tails)
        observations, labels, invalid = defaultdict(list), defaultdict(set), set()
        literal = defaultdict(set)
        for p,attrs in self.raw.items():
            for d,g in relations:
                if d[0] != g[0] or categories[p] != g[0] or d == g:
                    continue
                if key(d[1]) in KEYS["brand"] | KEYS["model"] or key(g[1]) in KEYS["brand"] | KEYS["model"]:
                    continue
                dv,gv = attrs.get(d,()),attrs.get(g,())
                if not dv or not gv:
                    continue
                # All explicit detail/general observations can veto an alias.
                for x in dv:
                    if safe_text(x):
                        literal[d,g,tokens(x)].update(gv)
                tail = tails[p]
                if not tail:
                    continue
                k=(d,g,tail.text)
                if len(dv)!=1 or len(gv)!=1 or not all(safe_text(v) for v in (*dv,*gv)):
                    invalid.add(k)
                    continue
                x,y=next(iter(dv)),next(iter(gv))
                detail=tokens(x)
                # A complete title suffix corroborates the structured detail.
                if self.titles[p][-len(detail):]!=detail:
                    invalid.add(k)
                    continue
                labels[k].add((detail,y))
                fam=self.families.get(p)
                if not fam or not signatures[p].get("raw_confirmed") or stores[p] is None:
                    continue
                observations[d,g].append(Observation(p,self.groups[p],stores[p],fam,detail,y,tail))
        self.labels = MappingProxyType({k:frozenset(v) for k,v in labels.items()})
        self.invalid = frozenset(invalid)
        self.literal = MappingProxyType({k:frozenset(v) for k,v in literal.items()})
        aliases=defaultdict(list)
        for (d,g),rows in observations.items():
            slots=defaultdict(list)
            for obs in rows:
                t=obs.tail
                slots[obs.store,obs.family,t.prefix,t.fields,t.form].append(obs)
            for slot in slots.values():
                by_alias=defaultdict(list)
                for obs in slot:
                    by_alias[obs.tail.text].append(obs)
                # Require a different, literally corroborated detail and class
                # in the same learned URL slot, not just repeated boilerplate.
                for alias, group in by_alias.items():
                    k=(d,g,alias)
                    if k in self.invalid or len(self.labels.get(k,()))!=1:
                        continue
                    detail,y=next(iter(self.labels[k]))
                    if alias==detail or self.literal.get(k,frozenset()) - {y}:
                        continue
                    if len({o.group for o in group})<2 or len({o.tail.values for o in group})<2:
                        continue
                    if not any(o.tail.text==o.detail and o.detail!=detail and o.general!=y
                               and (d,g,o.tail.text) not in self.invalid
                               and self.labels.get((d,g,o.tail.text))=={(o.detail,o.general)}
                               and self.literal.get((d,g,o.detail))=={o.general}
                               for o in slot):
                        continue
                    aliases[k].extend(group)
        self.aliases=MappingProxyType({k:tuple(sorted(v,key=lambda o:o.offer)) for k,v in aliases.items()})

    def propose(self,p,d,g,fragment,family):
        result=self.propose_details(p,d,g,fragment,family)
        return result["value"] if result else None

    def propose_details(self,p,d,g,fragment,family):
        if not family or self.families.get(p)!=family or not safe_text(fragment):
            return None
        if self.categories.get(p)!=g[0] or self.stores.get(p) is None:
            return None
        attrs=self.raw.get(p,{})
        if attrs.get(d) or attrs.get(g):
            return None
        alias=tokens(fragment)
        if not alias or self.titles[p][-len(alias):]!=alias:
            return None
        tail=self.tails.get(p)
        if not tail or tail.text!=alias:
            return None
        k=(d,g,alias)
        if k in self.invalid or len(self.labels.get(k,()))!=1:
            return None
        detail,value=next(iter(self.labels[k]))
        sources=[o for o in self.aliases.get(k,()) if o.family!=family and o.store!=self.stores[p]
                 and o.group!=self.groups[p]]
        slots=defaultdict(list)
        for o in sources:
            t=o.tail
            slots[o.store,o.family,t.prefix,t.fields,t.form].append(o)
        sources=[o for rows in slots.values()
                 if len({r.group for r in rows})>=2 and len({r.tail.values for r in rows})>=2
                 for o in rows]
        if not sources:
            return None
        # The target family independently corroborates the exact detail and
        # general value in distinct configurations at another merchant.
        if self.exact.propose(p,d,g," ".join(detail),family,self.stores[p])!=value:
            return None
        refs=self.exact.evidence.get(((d,g,detail),family),())
        return {"value":value,"alias_source_offer_ids":sorted({o.offer for o in sources}),
                "family_reference_offer_ids":sorted({r[0] for r in refs
                     if r[1]!=self.groups[p] and r[2]!=self.stores[p]}),
                "detail":" ".join(detail)}

