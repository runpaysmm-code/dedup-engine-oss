"""Exact whole-value transfer across observed variants, not product matching."""
from collections import defaultdict
from types import MappingProxyType
import re

from dedup_engine.learning.hierarchical_values import safe_text, tokens


def family_key(sig):
    if sig.get("known") and sig.get("anchor") and not sig.get("boundary_provisional"):
        return tuple(sig["anchor"])
    return None


class ExactFamilyValues:
    def __init__(self, raw, signatures, relations, categories, stores, canonical):
        self.group = MappingProxyType({p:c["canonical_id"] for c in canonical for p in c["members"]})
        evidence, labels, invalid = defaultdict(list), defaultdict(set), set()
        for p, attrs in raw.items():
            sig = signatures.get(p, {})
            fam = family_key(sig)
            for d,g in relations:
                if categories[p] != g[0]:
                    continue
                dv,gv = attrs.get(d,set()),attrs.get(g,set())
                if not dv or not gv:
                    continue
                for x in dv:
                    if not safe_text(x):
                        continue
                    k=(d,g,tokens(x))
                    if len(dv)!=1 or len(gv)!=1 or not all(safe_text(v) for v in gv):
                        invalid.add(k)
                        continue
                    y=next(iter(gv))
                    labels[k].add(y)
                    if fam and sig.get("raw_confirmed") and stores[p] is not None:
                        # Require evidence of distinct configurations rather than
                        # counting repeated listings of the same configuration.
                        nums=tuple(sorted((f,next(iter(vs))) for f,vs in attrs.items()
                                   if f not in (d,g) and len(vs)==1
                                   and isinstance(next(iter(vs)),str)
                                   and re.fullmatch(r"\d+(?:[.,]\d+)?(?:\s+[^\W\d_]+)?",next(iter(vs)))))
                        evidence[k,fam].append((p,self.group[p],stores[p],y,nums))
        self.labels=MappingProxyType({k: frozenset(v) for k,v in labels.items()})
        self.invalid=frozenset(invalid)
        self.evidence=MappingProxyType({k:tuple(v) for k,v in evidence.items()})

    def propose(self,p,d,g,fragment,family,store):
        if not family or store is None or not safe_text(fragment):
            return None
        k=(d,g,tokens(fragment))
        if k in self.invalid or len(self.labels.get(k,()))!=1:
            return None
        rows=[r for r in self.evidence.get((k,family),())
              if r[1]!=self.group[p] and r[2]!=store]
        # Distinct numeric observations in one common field demonstrate
        # different configurations. A duplicated listing does not vote twice.
        by_field=defaultdict(lambda:defaultdict(set))
        for _,group,source_store,_,nums in rows:
            for f,v in nums:
                by_field[source_store,f][group].add(v)
        if not any(len({next(iter(v)) for v in groups.values() if len(v)==1})>=2
                   for groups in by_field.values()):
            return None
        return next(iter(self.labels[k]))


    def propose_corroborated(self,p,d,g,fragment,family,store,h):
        """One exact detail observation can establish role, not class alone.

        A separately learned, semantically discriminated base and multiple
        independent raw class families must corroborate the observed label.
        No copying a family constant or inferring from an unmatched title.
        """
        if not family or store is None or not safe_text(fragment):
            return None
        k=(d,g,tokens(fragment))
        if k in self.invalid or len(self.labels.get(k,()))!=1:
            return None
        rows=[r for r in self.evidence.get((k,family),())
              if r[1]!=self.group[p] and r[2]!=store]
        if not rows:
            return None
        value=next(iter(self.labels[k]))
        independent=h.learn(d,g,family)
        if independent["root"](value)!=value or value not in independent["targets"]:
            return None
        if len({fam for fam,_,y in independent["rows"] if independent["root"](y)==value})<h.min_families:
            return None
        ts=tokens(fragment)
        if not ts or h.semantic(g,ts[-1],independent["targets"])[0]!=value:
            return None
        plausible={h.semantic(g,t,independent["targets"])[0] for t in ts}-{None}
        if plausible!={value}:
            return None
        return value
