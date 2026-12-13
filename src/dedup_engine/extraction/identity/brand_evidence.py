"""Brand evidence audit independent of Model; no commercial vocabulary.

URL text is corroborating representation, not independent brand ground truth.
Structured observations are a separate source of semantic evidence.
"""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import urlsplit, unquote
from .previous.adaptive_brand_model import tok, find
from .v2 import scan, key
from .brand_slots import BrandSlotSnapshot


def slug(row):
    raw = row.get("url_product")
    if not isinstance(raw, str):
        return ()
    try:
        path = urlsplit(raw).path.rstrip("/")
        return tok(unquote(path.rsplit("/", 1)[-1]))
    except ValueError:
        return ()


@dataclass(frozen=True)
class Validation:
    candidate: str | None
    grade: str
    url_candidate: str | None = None
    source_stores: int = 0
    source_contexts: int = 0
    filter_eligible: bool = False


class BrandEvidenceSnapshot:
    def __init__(self, rows, min_support=2):
        rows = list(rows)
        self.slots = BrandSlotSnapshot(rows)
        if min_support < 2:
            raise ValueError("At least two supporting observations required")
        self.min_support = min_support
        support = defaultdict(set)
        seeds = defaultdict(lambda: {"stores":set(), "contexts":set()})
        contradictions = set()
        for row in rows:
            cat, store = row.get("category"), row.get("store")
            if cat is None or store is None:
                continue
            p = self.slots.propose(row)
            t, u = tok(row.get("title") or ""), slug(row)
            rest = t[len(p.prefix):] if p.candidate else ()
            if len(rest) >= 2:
                # Align the observed head and next token; learn URL boilerplate
                # using distinct title slot occupants rather than fixed offsets.
                hits = find(u, rest[:2])
                if len(hits) == 1:
                    support[cat, store, u[:hits[0]]].add(rest[0])
            field = scan(row, "brand")
            if field["conflict"]:
                for v in field["records"]:
                    if v["valid"]:
                        contradictions.add((cat, tok(v["raw_value"])))
            if not field["value"] or not field["seed"] or field["conflict"]:
                continue
            b = tok(field["value"])
            # Record contradictions before testing whether the explicit brand
            # occurs in the title; a missing explicit span can be the conflict.
            if p.candidate and (tok(p.candidate) != b or key(field["value"]) != p.candidate):
                contradictions.add((cat,b))
                contradictions.add((cat,tok(p.candidate)))
                continue
            hits = find(t, b)
            if len(hits) != 1 or hits[0]+len(b) >= len(t):
                continue
            v = seeds[cat,b]
            v["stores"].add(store)
            v["contexts"].add(t[hits[0]+len(b):])
        self.url_prefixes = MappingProxyType({k:frozenset(v) for k,v in support.items()
                                              if len(v)>=min_support})
        self.seeds = MappingProxyType({k:(frozenset(v["stores"]),frozenset(v["contexts"]))
                                       for k,v in seeds.items() if k not in contradictions})

    def validate(self, row):
        cat, store = row.get("category"), row.get("store")
        p = self.slots.propose(row)
        field = scan(row, "brand")
        if field["conflict"]:
            return Validation(None,"structured_conflict")
        if not p.candidate:
            return Validation(None,"no_structural_proposal")
        u = slug(row)
        prefix = [k[2] for k in self.url_prefixes if k[:2]==(cat,store)
                  and len(k[2])<len(u) and u[:len(k[2])]==k[2]]
        # Resolve overlapping URL prefixes using their own learned occupants,
        # not the target's title candidate. Never choose the longest prefix
        # blindly or suppress a second supported interpretation.
        heads = {u[len(x)] for x in prefix}
        supported = {u[len(x)] for x in prefix
                     if u[len(x)] in self.url_prefixes[cat,store,x]}
        if len(supported) > 1 or (not supported and len(heads) != 1):
            return Validation(p.candidate,"url_missing_or_ambiguous")
        head = next(iter(supported or heads))
        expected = tok(p.candidate)
        alias = self.slots.aliases.get((cat,head))
        direct = (head,) == expected
        alias_agrees = bool(alias and tok(alias[0])==expected)
        if not (direct or alias_agrees):
            # A code or family fragment is not a contrary brand.
            competing = head in self.slots.shared.get(cat, ()) or bool(alias)
            return Validation(p.candidate,"representation_disagreement" if competing else "url_uninformative_head",head)
        # Exclude the target's own structured observation from promotion:
        # a target lacking Brand must be supported by independently supplied
        # attributes on other catalog offers, in at least two stores.
        stores, contexts = self.seeds.get((cat,expected),(frozenset(),frozenset()))
        n,m=len(stores),len(contexts)
        if (direct and not field["value"] and
            p.reason == "cross_store_slot_candidate" and
            n>=self.min_support and m>=self.min_support):
            return Validation(p.candidate,"structured_reference_corroborated",head,n,m,True)
        grade = ("family_representation_corroborated" if alias_agrees and not direct
                 else "weak_slot_representation_corroborated" if p.reason=="unverified_slot_candidate"
                 else "direct_representation_corroborated")
        return Validation(p.candidate,grade,head,n,m)
