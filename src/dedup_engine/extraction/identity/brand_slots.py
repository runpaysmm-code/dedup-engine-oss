"""Frozen, model-free structural brand proposals. No brand-name vocabulary.

The learner observes titles only, scoped to category and store. Cross-store
alignment is structural evidence, not semantic proof of a brand.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType

from .previous.adaptive_brand_model import tok


@dataclass(frozen=True)
class BrandProposal:
    candidate: str | None
    reason: str
    prefix: tuple = ()
    alternatives: tuple = ()
    evidence: int = 0


class BrandSlotSnapshot:
    def __init__(self, rows, min_branches=2):
        if min_branches < 2:
            raise ValueError("At least two distinct continuations are required")
        nodes = defaultdict(lambda: defaultdict(set))
        titles = set()
        for row in rows:
            cat, store = row.get("category"), row.get("store")
            t = tok(row.get("title") or "")
            if cat is None or store is None or len(t) < 2:
                continue
            titles.add((cat, store, t))
            for i in range(len(t)-1):
                nodes[cat, store, t[:i]][t[i]].add(t[i+1])
        # Align branching prefix nodes through distinct shared continuations.
        # No assumed prefix length, language, field name or commercial token.
        support = defaultdict(set)
        ambiguous_prefixes = set()
        by_category = defaultdict(list)
        for k, branches in nodes.items():
            if len(branches) >= min_branches:
                by_category[k[0]].append((k, branches))
        for cat, entries in by_category.items():
            for (a, x), (b, y) in combinations(entries, 2):
                if a[1] == b[1]:
                    continue
                shared = {w for w in x.keys() & y.keys() if x[w] & y[w]}
                if len(shared) >= min_branches:
                    support[a].update(shared)
                    support[b].update(shared)
                    # A shared final prefix token might itself be the only
                    # brand. Titles alone cannot distinguish it from boilerplate.
                    if a[2] and b[2] and a[2][-1] == b[2][-1]:
                        ambiguous_prefixes.update((a, b))
        # Once a child is a cross-store-supported slot, never descend through
        # it to learn a deeper model/family prefix as a generic category prefix.
        accepted = {}
        for k in sorted(support, key=lambda k:(len(k[2]), str(k))):
            cat, store, p = k
            if any(p[i] in support.get((cat, store, p[:i]), ()) for i in range(len(p))):
                continue
            if k not in ambiguous_prefixes:
                accepted[k] = frozenset(support[k])
        self.slots = MappingProxyType(accepted)
        self.ambiguous_prefixes = frozenset(ambiguous_prefixes)
        self.shared = MappingProxyType({
            cat: frozenset(w for (c, _, _), ws in accepted.items() if c == cat for w in ws)
            for cat in by_category
        })
        # A family-like token may appear both with and without a preceding
        # observed brand-slot token. Learn only an unambiguous association
        # supported by distinct aligned following tokens; do not promote it.
        direct = defaultdict(set)
        bare = defaultdict(set)
        for cat, store, t in titles:
            p = self._prefix(cat, store, t)
            if p is None:
                continue
            rest = t[len(p):]
            if len(rest) < 2:
                continue
            if rest[0] in self.shared.get(cat, ()) and len(rest) >= 3:
                direct[cat, rest[1], rest[0]].add(rest[2])
            else:
                bare[cat, rest[0]].add(rest[1])
        owners = defaultdict(dict)
        for (cat, family, candidate), contexts in direct.items():
            owners[cat, family][candidate] = contexts
        aliases = {}
        for (cat, family), options in owners.items():
            if family in self.shared.get(cat, ()) or len(options) != 1:
                continue
            candidate, contexts = next(iter(options.items()))
            overlap = contexts & bare.get((cat, family), set())
            if len(overlap) >= min_branches:
                aliases[cat, family] = (candidate, len(overlap))
        self.aliases = MappingProxyType(aliases)

    def _prefix(self, cat, store, t):
        # A longer prefix is allowed only when it did not descend through
        # a supported candidate (filtered during learning).
        matches = [p for c,s,p in self.slots if c == cat and s == store
                   and len(p) < len(t) and t[:len(p)] == p]
        return max(matches, key=len) if matches else None

    def propose(self, row):
        cat, store = row.get("category"), row.get("store")
        t = tok(row.get("title") or "")
        p = self._prefix(cat, store, t)
        if p is None or len(t)-len(p) < 2:
            ambiguous = any(c==cat and s==store and t[:len(pre)]==pre
                            for c,s,pre in self.ambiguous_prefixes)
            return BrandProposal(None, "ambiguous_shared_prefix" if ambiguous else "no_supported_title_slot")
        head = t[len(p)]
        alias = self.aliases.get((cat, head))
        if alias:
            candidate, n = alias
            return BrandProposal(candidate, "structural_family_candidate", p, (head,), n)
        if head in self.shared.get(cat, ()):
            n = sum(head in v for (c,_,_),v in self.slots.items() if c==cat)
            return BrandProposal(head, "cross_store_slot_candidate", p, (), n)
        # Rare or unseen slot occupants remain proposals, not verified names.
        # Purely numeric heads are too ambiguous to propose as identities.
        if not any(ch.isalpha() for ch in head):
            return BrandProposal(None, "ambiguous_numeric_slot", p)
        return BrandProposal(head, "unverified_slot_candidate", p)
