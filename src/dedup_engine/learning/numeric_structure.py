"""Contextual component order learned only from current-job seed pairs."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
import re

from dedup_engine.learning.component_evidence import extract
from dedup_engine.learning.component_mapping import discover, index, compare
from dedup_engine.normalization.text import text_hygiene
from dedup_engine.storage.specifications import parse_specs
from dedup_engine.config.global_config import UNIT_MAP
from dedup_engine.learning.same_field_order import learn_same_field


def format_key(raw):
    if not isinstance(raw, str):
        return None
    if ";" in raw:
        return ("list", len(raw.split(";")))
    if re.search(r"\d\s*[xX×х]\s*\d", raw):
        return ("compound", len(re.split(r"\s*[xX×х]\s*", raw)))
    return ("scalar",)


def context_keys(family, form):
    shape=tuple(re.sub(r"\d+", "#", x) for x in family)
    # A model lineage can share the same representation schema across
    # variants with extra suffixes. Learn nested shapes from the current
    # catalog, not a product-name list or a majority order.
    prefixes=tuple(("shape_prefix_format",shape[:n],form)
                   for n in range(len(shape),1,-1))
    return (("shape_format",shape,form),*prefixes,
            ("root_format",family[:1],form),("format",form))


def supported_order(observations, family, form, order):
    if order is None:
        return False
    for key in context_keys(family, form):
        rows = [row for row in observations if key in context_keys(row[0], row[2])]
        families = {row[0] for row in rows}
        if (len(rows) >= 5 and len(families) >= 3 and len(families - {family}) >= 2
                and {row[1] for row in rows} == {order}):
            return True
    return False


def explicit_labels(field):
    match = re.search(r"\(([^()]*)\)\s*$", field)
    if not match:
        return None
    parts = tuple(x.strip() for x in re.split(r"\s+[xX]\s+|\s*×\s*|\s*;\s*|\s*,\s*", match[1]))
    return parts if len(parts) >= 2 and all(parts) and len(set(parts)) == len(parts) else None


def strip_unit(field):
    match = re.search(r"\(([^()]*)\)\s*$", field)
    if match and match[1].strip() in UNIT_MAP:
        return field[:match.start()].strip()
    return field


def _axis_tokens(field):
    return tuple(re.findall(r"[^\W\d_]+|\d+", text_hygiene(field), re.UNICODE))


def axis_labels(field):
    """Return None for no declared axes, () for invalid declarations."""
    match = re.search(r"\(([^()]*)\)\s*$", field)
    if not match:
        return None
    parts = re.split(r"\s+[xX]\s+|\s*×\s*|\s*;\s*|\s*,\s*", match[1])
    if len(parts) < 2:
        return None
    labels = tuple(_axis_tokens(x) for x in parts)
    return labels if all(labels) and len(set(labels)) == len(labels) else ()


def explicit_order_ok(source_field, order):
    labels = axis_labels(source_field)
    return None if labels is None else tuple(_axis_tokens(strip_unit(x)) for x in order) == labels


def explicit_permutation_ok(left_field, right_field, order):
    left,right = axis_labels(left_field),axis_labels(right_field)
    if left is None and right is None:
        return None
    if not left or not right or len(left) != len(order) or len(right) != len(order) or set(left) != set(right):
        return False
    return tuple(left.index(x) for x in right) == order


@dataclass(frozen=True)
class NumericStructureSnapshot:
    offers: object
    relations: object
    rules: object
    field_map: object
    formats: object
    signatures: object
    populations: object
    frequency: object
    same_field: object = None


def learn_numeric_structure(products, records, signatures, seed_pairs):
    evidence, _ = extract(products)
    offers = index(evidence)
    relations, _ = discover(evidence)
    field_options, raw_options = defaultdict(set), defaultdict(set)
    for r in records:
        if not r["boolean"]:
            field_options[r["pid"], text_hygiene(str(r["raw_name"]))].add(r["filter"])
    # Format comes from the original unsplit specification, not scalar fragments.
    for p, product in enumerate(products):
        for name, raw in parse_specs(product):
            if isinstance(name, str) and isinstance(raw, str):
                raw_options[p, text_hygiene(name)].add(raw)
    fields = {k: next(iter(v)) for k, v in field_options.items() if len(v) == 1}
    formats = {k: format_key(next(iter(v))) for k, v in raw_options.items() if len(v) == 1}
    rules, populations, frequency = defaultdict(set), defaultdict(set), defaultdict(set)
    for p, prod in enumerate(products):
        populations[str(prod["category_id"])].add(p)
    families = {p: tuple(s["anchor"]) for p, s in signatures.items()
                if s.get("known") and s.get("anchor") and not s.get("boundary_provisional")}
    def scope(p):
        prod = products[p]
        return str(prod["category_id"]), str(prod["store_id"]), p
    for key, rel in relations.items():
        cat, store, field, domain, arity = rel.source
        for (c, st, p), row in offers.items():
            if c != cat:
                continue
            if st == store:
                entry = row.get(field)
                if entry and entry[0] == domain and len(entry[1]) == arity:
                    frequency[key, tuple(sorted(entry[1]))].add(p)
            elif st == rel.target_store:
                vals = [row.get(f) for f in rel.fields]
                if all(v and v[0] == domain and len(v[1]) == 1 for v in vals):
                    frequency[key, tuple(sorted(v[1][0] for v in vals))].add(p)
        for a, b in sorted(seed_pairs):
            family = families.get(a)
            if not family or families.get(b) != family:
                continue
            for source, target in ((a, b), (b, a)):
                if (scope(source)[:2], scope(target)[:2]) != ((cat, store), (cat, rel.target_store)):
                    continue
                v = offers.get(scope(source), {}).get(field)
                if not v or v[0] != domain or len(v[1]) != arity:
                    continue
                scalars = {f: z[1][0] for f, z in offers.get(scope(target), {}).items()
                           if z[0] == domain and len(z[1]) == 1}
                status, order = compare(v[1], scalars, rel.fields)
                form = (formats.get((source, field)), tuple(formats.get((target, f)) for f in rel.fields))
                if form[0] is None or any(x is None for x in form[1]):
                    continue
                if status != "unique_exact" or explicit_order_ok(field, order) is False:
                    continue
                rules[key].add((family, order, form, source, target))
    return NumericStructureSnapshot(
        MappingProxyType({k: MappingProxyType(v) for k, v in offers.items()}), relations,
        MappingProxyType({k: tuple(sorted(v, key=repr)) for k, v in rules.items()}),
        MappingProxyType(fields), MappingProxyType(formats), MappingProxyType(families),
        MappingProxyType({k: len(v) for k, v in populations.items()}),
        MappingProxyType({k: len(v) for k, v in frequency.items()}),
        learn_same_field(offers, fields, formats, families, products, seed_pairs,
                         explicit_order=explicit_permutation_ok))
