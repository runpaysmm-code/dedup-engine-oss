"""Run-local component relationship candidates, not semantic or merge authority."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import comb
from types import MappingProxyType


@dataclass(frozen=True)
class Evidence:
    offer: int
    category: str
    store: str
    field: str
    domain: tuple
    values: tuple


@dataclass(frozen=True)
class Relation:
    source: tuple
    target_store: str
    fields: tuple
    overlap: int
    source_distinct: int
    target_distinct: int
    runner_up: int


def index(rows):
    by_offer = defaultdict(lambda: defaultdict(set))
    for row in rows:
        key = (row.category, row.store, row.offer)
        by_offer[key][row.field].add((row.domain, row.values))
    # Identical duplicate observations are harmless; contradictory fields abstain.
    return {
        key: {field: next(iter(values)) for field, values in fields.items() if len(values) == 1}
        for key, fields in by_offer.items()
    }


def discover(rows, *, min_distinct=2, max_combinations=4096):
    """Discover unique best structural hypotheses from current raw values only.

    Overlap is counted by distinct unordered numeric signatures, not offers.
    No product identity anchors or historical labels are accepted by this API.
    """
    offers = index(rows)
    compounds = defaultdict(set)
    scalar_fields = defaultdict(set)
    target_offers = defaultdict(list)
    for (category, store, offer), fields in offers.items():
        target_offers[(category, store)].append(fields)
        for field, (domain, values) in fields.items():
            if len(values) > 1:
                compounds[(category, store, field, domain, len(values))].add(tuple(sorted(values)))
            elif len(values) == 1:
                scalar_fields[(category, store, domain)].add(field)
    relations = {}
    diagnostics = {}
    for scope, signatures in sorted(compounds.items()):
        category, source_store, field, domain, arity = scope
        for (cat, store, dim), names in sorted(scalar_fields.items()):
            if cat != category or dim != domain or store == source_store:
                continue
            key = scope + (store,)
            if len(names) < arity:
                diagnostics[key] = ("insufficient_fields", 0, 0)
                continue
            if comb(len(names), arity) > max_combinations:
                diagnostics[key] = ("search_limit", 0, 0)
                continue
            ranked = []
            for candidate in combinations(sorted(names), arity):
                observed = set()
                for fields in target_offers[(cat, store)]:
                    values = [fields.get(f) for f in candidate]
                    if all(v is not None and v[0] == domain and len(v[1]) == 1 for v in values):
                        observed.add(tuple(sorted(v[1][0] for v in values)))
                overlap = len(signatures & observed)
                ranked.append((overlap, candidate, len(observed)))
            ranked.sort(key=lambda x: (-x[0], x[1]))
            score, candidate, target_distinct = ranked[0]
            runner_up = ranked[1][0] if len(ranked) > 1 else 0
            if score < min_distinct or score == runner_up:
                diagnostics[key] = ("insufficient_or_tied_overlap", score, runner_up)
                continue
            relations[key] = Relation(scope, store, candidate, score, len(signatures), target_distinct, runner_up)
            diagnostics[key] = ("candidate", score, runner_up)
    return MappingProxyType(relations), MappingProxyType(diagnostics)


def compare(compound, scalars, fields):
    """Compare one already associated offer pair. Never infer missing values."""
    if len(compound) != len(fields) or any(f not in scalars for f in fields):
        return "missing", ()
    values = tuple(scalars[f] for f in fields)
    if Counter(compound) != Counter(values):
        return "conflict", ()
    if len(set(compound)) != len(compound):
        return "ambiguous_positions", ()
    by_value = dict(zip(values, fields))
    return "unique_exact", tuple(by_value[v] for v in compound)
