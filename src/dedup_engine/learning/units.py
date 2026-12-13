"""Observe quantity suffix evidence without assigning physical meaning."""
import re
from decimal import Decimal
from collections import defaultdict
from dedup_engine.config.global_config import BRAND_SPEC_KEYS, MODEL_SPEC_KEYS
from dedup_engine.normalization.text import is_missing, text_hygiene, split_value
from dedup_engine.storage.specifications import parse_specs


def observed_quantity(raw):
    if not isinstance(raw, str):
        return None
    match = re.fullmatch(r'([+-]?\d+(?:[.,]\d+)?)\s*([^\W\d_]+)', raw.strip())
    if not match:
        return None
    number, suffix = match.groups()
    return {'number': Decimal(number.replace(',', '.')), 'unit': suffix}

def learn_blocking_units(products, min_unit_products):
    """Observe numeric suffixes without claiming a physical meaning. No unit whitelist."""
    support = defaultdict(set)
    spellings = defaultdict(set)
    local = defaultdict(set)
    for pid, p in enumerate(products):
        cat = p["category_id"]
        for name, raw in parse_specs(p):
            if is_missing(name) or is_missing(raw) or text_hygiene(name) in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS:
                continue
            for part in split_value(raw)[0]:
                q = observed_quantity(part)
                if q is None:
                    continue
                unit = q["unit"]
                if not unit.isalpha():
                    continue
                key = (cat, unit.lower())
                support[key].add(pid)
                spellings[key].add(unit)
                local[pid].add((q["number"], unit.lower()))
    learned = defaultdict(set)
    for (cat, unit), ids in support.items():
        if len(ids) >= min_unit_products:
            learned[cat].add(unit)
    return learned, support, spellings, local


