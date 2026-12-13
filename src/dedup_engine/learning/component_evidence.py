"""Current-job physical component evidence; no evaluator or historical data."""
from collections import Counter, defaultdict
import re
import unicodedata
from dedup_engine.storage.specifications import parse_specs
from dedup_engine.config.global_config import UNIT_MAP
from dedup_engine.normalization.text import text_hygiene
from dedup_engine.normalization.physical_parser import explicit_units
from dedup_engine.normalization.safe_physical import SafePhysicalEvidence
from dedup_engine.learning.component_mapping import Evidence

def extract(products):
    safe = SafePhysicalEvidence()
    parser = safe.parser
    rows = []
    counts = Counter()
    for offer, product in enumerate(products):
        category, store = str(product["category_id"]), str(product["store_id"])
        fields = defaultdict(set)
        for field, raw in parse_specs(product["specifications"]):
            counts["specifications"] += 1
            if isinstance(field, str) and isinstance(raw, str):
                fields[text_hygiene(field)].add(raw)
        for field, originals in fields.items():
            if len(originals) != 1:
                counts["duplicate_conflicting_field"] += 1
                continue
            raw = next(iter(originals))
            if not re.match(r"^[+-]?[0-9]", unicodedata.normalize("NFKC", raw).strip()):
                continue
            match = re.search(r"\(([^()]+)\)\s*$", field)
            hint = match.group(1).strip() if match else None
            hint = hint if hint in UNIT_MAP else None
            refs = set(explicit_units(parser, raw))
            if hint:
                refs.add(hint)
            for ref in sorted(refs):
                z = safe.parse(raw, field_name=field, reference=ref, unit_hint=hint)
                if z is None:
                    continue
                unit = parser._unit(z.unit)
                domain = tuple(sorted((k,str(v)) for k,v in unit.dimensionality.items()))
                if not domain:
                    continue
                base = parser.ureg.get_base_units(unit)[1]
                converted = tuple(parser._convert(v, unit, base) for v in z.values)
                if any(v is None for v in converted):
                    continue
                rows.append(Evidence(offer, category, store, field, domain, converted))
                counts["scalar_evidence" if len(converted)==1 else "compound_evidence"] += 1
                break
    return tuple(rows), dict(counts)

