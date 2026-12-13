"""Same-field order evidence scoped by category, stores, field and physical domain."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType


def permutation(left, right):
    """Return a unique positional correspondence; repeated components abstain."""
    if len(left) != len(right) or len(set(left)) != len(left) or set(left) != set(right):
        return None
    return tuple(left.index(v) for v in right)


@dataclass(frozen=True)
class SameFieldSnapshot:
    observations: object
    rules: object
    frequency: object


def learn_same_field(offers, field_map, formats, families, products, seed_pairs,
                     *, explicit_order):
    entries = defaultdict(list)
    for (cat, store, pid), row in offers.items():
        for raw_field, (domain, values) in row.items():
            field = field_map.get((pid, raw_field))
            form = formats.get((pid, raw_field))
            if field is not None and form is not None:
                entries[pid, field].append((raw_field, domain, values, form))
    observed = {k: v[0] for k,v in entries.items()
                if len(v) == 1 and len(v[0][2]) > 1}
    by_pid = defaultdict(dict)
    frequency = defaultdict(set)
    for (pid, field), value in observed.items():
        raw, domain, values, form = value
        by_pid[pid][field] = value
        category = str(products[pid]["category_id"])
        frequency[category, field, domain, tuple(sorted(values))].add(pid)
    rules = defaultdict(set)
    for a,b in sorted(seed_pairs):
        family = families.get(a)
        if not family or families.get(b) != family:
            continue
        pa,pb = products[a],products[b]
        ca,cb = str(pa["category_id"]),str(pb["category_id"])
        sa,sb = str(pa["store_id"]),str(pb["store_id"])
        if ca != cb or sa == sb:
            continue
        if sa > sb:
            a,b,sa,sb = b,a,sb,sa
        for f in by_pid[a].keys() & by_pid[b].keys():
            ra,da,va,fa = by_pid[a][f]
            rb,db,vb,fb = by_pid[b][f]
            order = permutation(va,vb) if da == db else None
            if order is None or explicit_order(ra,rb,order) is False:
                continue
            k = (ca,sa,sb,f,da,len(va))
            rules[k].add((family,order,(fa,fb),a,b))
    return SameFieldSnapshot(
        MappingProxyType(observed),
        MappingProxyType({k:tuple(sorted(v,key=repr)) for k,v in rules.items()}),
        MappingProxyType({k:len(v) for k,v in frequency.items()}))
