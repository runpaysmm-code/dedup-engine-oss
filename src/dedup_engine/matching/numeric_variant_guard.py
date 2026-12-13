"""Experimental numeric variant guard. No commercial names or evaluator labels."""
from collections import defaultdict
from itertools import combinations
import re
import unicodedata
from dedup_engine.config.global_config import MODEL_SPEC_KEYS, BRAND_SPEC_KEYS, UNIT_MAP, V11_FREQUENCY_UNITS
from dedup_engine.normalization import text_hygiene, normalize_quantity, is_missing
from dedup_engine.storage.specifications import parse_specs
from dedup_engine.extraction.tokenization import tokens

QUANTITY = re.compile(r"[+-]?\d+(?:\.\d+)?\s+([^\d\s].*)")
TITLE_QUANTITY = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?\s*[^\W\d_]+(?!\w)")
MIN_DISTINCT_MODELS = 2


def quantity_unit(value):
    match = QUANTITY.fullmatch(value)
    if not match:
        return None
    unit = match.group(1)
    return unit if unit in UNIT_MAP.values() or unit in V11_FREQUENCY_UNITS else None


def comparable(a, b):
    ua, ub = quantity_unit(a), quantity_unit(b)
    # GB/TB share the globally approved commercial storage normalization.
    # Unknown or physically different units must not become hard conflicts.
    return bool(ua and ub and (ua == ub or {ua, ub} == {"gb", "tb"}))


def positions(seq, part):
    return [i for i in range(len(seq)-len(part)+1) if seq[i:i+len(part)] == part] if part else []


class NumericVariantEvidence:
    def __init__(self, products, records, filter_unit):
        self.products = products
        self.profiles = {}
        self.explicit_quantities = {}
        self.models = {}
        self.conflicted = set()
        same = defaultdict(list)
        for pid, product in enumerate(products):
            raw = defaultdict(set)
            explicit = defaultdict(set)
            for k,v in parse_specs(product):
                if not isinstance(k,str) or is_missing(k) or is_missing(v):
                    continue
                key = text_hygiene(k)
                value = text_hygiene(v) if key in MODEL_SPEC_KEYS | BRAND_SPEC_KEYS else normalize_quantity(v,filter_unit(key))
                raw[key].add(value)
                if key not in MODEL_SPEC_KEYS | BRAND_SPEC_KEYS:
                    q = normalize_quantity(v)
                    if quantity_unit(q):
                        explicit[key].add(q)
            profile = {k:next(iter(v)) for k,v in raw.items() if len(v)==1}
            if any(len(v)>1 for v in raw.values()):
                self.conflicted.add(pid)
            self.profiles[pid] = profile
            self.explicit_quantities[pid] = {
                k: next(iter(values)) for k, values in explicit.items()
                if len(values) == 1 and profile.get(k) == next(iter(values))
            }
            model = {profile[k] for k in MODEL_SPEC_KEYS if k in profile}
            if len(model)==1 and pid not in self.conflicted:
                m=tuple(tokens(next(iter(model))))
                if len(positions(tokens(text_hygiene(product.get("title") or "")),list(m)))==1:
                    self.models[pid]=m
                    same[(product["category_id"],product["store_id"],m,text_hygiene(product["title"]))].append(pid)
        support = defaultdict(set)
        for (cat,store,m,title), ids in same.items():
            for i,j in combinations(ids,2):
                a,b=self.profiles[i],self.profiles[j]
                if a.keys()!=b.keys():
                    continue
                diff=[k for k in a if a[k]!=b[k]]
                if len(diff)!=1:
                    continue
                k=diff[0]
                if k in MODEL_SPEC_KEYS | BRAND_SPEC_KEYS:
                    continue
                if comparable(a[k], b[k]):
                    support[cat,store,k].add(m)
        self.roles={k:frozenset(v) for k,v in support.items() if len(v)>=MIN_DISTINCT_MODELS}
        self.fields=defaultdict(lambda:defaultdict(set))
        for r in records:
            pid=r["pid"]
            if r["boolean"] or r["is_list"] or pid in self.conflicted:
                continue
            key=text_hygiene(r["raw_name"])
            value=self.profiles[pid].get(key)
            if value and quantity_unit(value):
                self.fields[pid][r["filter"]].add((key,value))
        self.audit=[]

    def title_support(self,pid,model,value):
        # Use the unchanged raw title; evidence never trims a model boundary.
        title=unicodedata.normalize("NFKC", self.products[pid].get("title") or "")
        hits=positions(tokens(text_hygiene(title)),list(model))
        if len(hits)!=1:
            return False
        for match in TITLE_QUANTITY.finditer(title):
            if len(tokens(title[:match.start()]))<hits[0]+len(model):
                continue
            raw=match.group()
            # No inferred unit hint for compact ambiguous symbols.
            if normalize_quantity(raw)==value:
                return True
        return False

    def conflicts(self,a,b):
        if a in self.conflicted or b in self.conflicted:
            return []
        pa,pb=self.products[a],self.products[b]
        if pa["category_id"]!=pb["category_id"] or pa["store_id"]==pb["store_id"]:
            return []
        models={self.models[p] for p in (a,b) if p in self.models}
        if len(models)!=1:
            return []
        model=next(iter(models))
        for pid in (a,b):
            explicit={tuple(tokens(v)) for k,v in self.profiles[pid].items() if k in MODEL_SPEC_KEYS}
            if explicit and explicit!={model}:
                return []
        if any(len(positions(tokens(text_hygiene(self.products[p].get("title") or "")),list(model)))!=1 for p in (a,b)):
            return []
        found=[]
        for f in sorted(self.fields[a].keys() & self.fields[b].keys()):
            aa,bb=self.fields[a][f],self.fields[b][f]
            if len(aa)!=1 or len(bb)!=1:
                continue
            (ka,va),=aa
            (kb,vb),=bb
            if va==vb or not comparable(va,vb):
                continue
            pa,pb=self.products[a],self.products[b]
            if not ((pa["category_id"],pa["store_id"],ka) in self.roles or (pb["category_id"],pb["store_id"],kb) in self.roles):
                continue
            # Distinct quantities of a learned field; require local title corroboration.
            if not (self.title_support(a,model,va) or self.title_support(b,model,vb)):
                continue
            found.append((f,va,vb,"adaptive_numeric_variant_contrast"))
        return found

    def direct_conflicts(self, a, b):
        """Bilateral raw-quantity evidence; independent of learned variant roles.

        Require the same explicit Model in both titles, exact original field
        identity, one explicit comparable quantity per offer and unambiguous
        local title corroboration. No field names or brand vocabulary.
        """
        if a in self.conflicted or b in self.conflicted:
            return []
        pa, pb = self.products[a], self.products[b]
        if pa["category_id"] != pb["category_id"] or pa["store_id"] == pb["store_id"]:
            return []
        model = self.models.get(a)
        if not model or self.models.get(b) != model:
            return []
        found = []
        for f in sorted(self.fields[a].keys() & self.fields[b].keys()):
            aa, bb = self.fields[a][f], self.fields[b][f]
            if len(aa) != 1 or len(bb) != 1:
                continue
            (ka, va), = aa
            (kb, vb), = bb
            if ka != kb or va == vb or not comparable(va, vb):
                continue
            if self.explicit_quantities[a].get(ka) != va or self.explicit_quantities[b].get(kb) != vb:
                continue
            # A quantity matching multiple original fields cannot establish
            # which attribute the title actually describes.
            if sum(v == va for v in self.profiles[a].values()) != 1 or sum(v == vb for v in self.profiles[b].values()) != 1:
                continue
            if self.title_support(a, model, va) and self.title_support(b, model, vb):
                found.append((f, va, vb, "bilateral_numeric_title_conflict"))
        return found

    def apply(self,a,b,result, *, include_learned=True):
        if result["status"] not in {"eligible","variant_unresolved"}:
            return result
        conflicts=self.direct_conflicts(a,b)
        if include_learned and not conflicts:
            conflicts=self.conflicts(a,b)
        if conflicts:
            result["hard"].extend(conflicts)
            result["status"]="hard_conflict"
            self.audit.append((a,b,conflicts))
        return result
