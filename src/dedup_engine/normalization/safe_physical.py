"""Experimental physical evidence adapter; legacy normalization remains authoritative.

A reference is supplied by the caller's validated field context. This adapter
does not discover field identities, publish facets, or authorize product merges.
"""
import unicodedata

from dedup_engine.config.global_config import UNIT_MAP
from dedup_engine.normalization.quantity import normalize_quantity
from dedup_engine.normalization.physical_parser import ATOM, SEP, PhysicalParser


class SafePhysicalEvidence:
    def __init__(self):
        self.parser = PhysicalParser(exact=True, metadata_guard=True)

    def parse(self, raw, *, field_name, reference=None, unit_hint=None):
        if not reference or not isinstance(raw, str):
            return None
        text = unicodedata.normalize("NFKC", raw).strip()
        chunks = SEP.split(text)
        parts, separators = chunks[::2], chunks[1::2]
        atoms = [ATOM.fullmatch(part.strip()) for part in parts]
        if not all(atoms):
            return None
        result = self.parser.parse(
            raw, field_name=field_name, target_unit=reference,
            unit_hint=unit_hint, compound=len(parts) > 1,
        )
        if result is None:
            return None
        units = [a.group("unit") for a in atoms]
        shared = (
            len(parts) > 1 and all(s != ";" for s in separators)
            and units[-1] and all(u is None for u in units[:-1])
        )
        for atom, spelling, expected in zip(atoms, units, result.values):
            source = spelling or (units[-1] if shared else unit_hint)
            # Do not let Pint reinterpret an approved catalog alias. Require
            # agreement with the existing canonical quantity normalization.
            alias = UNIT_MAP.get(source.lower()) if source else None
            if alias is None:
                continue
            canonical = normalize_quantity(
                atom.group("number") + " " + source, hint=alias,
            )
            check = self.parser.parse(
                canonical, field_name=field_name, target_unit=reference,
                compound=False,
            )
            if check is None or check.values != (expected,):
                return None
        return result
