"""Contextual physical quantity parser. No commercial or category vocabulary.

A parsed tuple is numeric evidence, not a semantic component assignment.
The caller must supply a physically meaningful target unit and a specification
context. Never call on titles or model strings.
"""
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from fractions import Fraction
import re
import unicodedata

import pint
from dedup_engine.config.global_config import UNIT_MAP, BRAND_SPEC_KEYS, MODEL_SPEC_KEYS
from dedup_engine.normalization.text import text_hygiene

# Explicit grammar only: no arithmetic expressions, ranges or identifier guesses.
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+|,[0-9]{1,2})?|0,[0-9]{3,})"
UNIT = r'(?:[^\W\d_]+|°[^\W\d_]+|")'
ATOM = re.compile(rf"(?P<number>{NUMBER})(?P<gap>\s*)(?P<unit>{UNIT})?")
SEP = re.compile(r"\s*(;|[x×х])\s*(?=[+-]?[0-9])")

@dataclass(frozen=True)
class Measurement:
    raw: str
    values: tuple
    unit: str

class PhysicalParser:
    def __init__(self, *, exact=False, metadata_guard=False):
        # A local registry uses exact decimal inputs, without a global adaptive cache.
        self.number_type = Fraction if exact else Decimal
        self.ureg = pint.UnitRegistry(case_sensitive=True, non_int_type=self.number_type)
        self.metadata_guard = metadata_guard
        self.printer_units = frozenset(self.ureg.get_group("Printer").members)

    def _is_printer(self, unit):
        # Pint supplies the base name of prefixed units.
        names = self.ureg.parse_unit_name(str(unit))
        return str(unit) in self.printer_units or any(
            base in self.printer_units for _, base, _ in names
        )

    def _blocked(self, source, target):
        if self.metadata_guard:
            return self._is_printer(source) or self._is_printer(target)
        return source in (self.ureg.pixel, self.ureg.css_pixel) or target in (self.ureg.pixel, self.ureg.css_pixel)

    def _convert(self, number, source, target):
        value = self.ureg.Quantity(number, source).to(target).magnitude
        if self.number_type is Fraction:
            if not isinstance(value, (int, Fraction)):
                return None
            value = Fraction(value)
            reverse = self.ureg.Quantity(value, target).to(source).magnitude
            if not isinstance(reverse, (int, Fraction)) or reverse != number:
                return None
            return value
        return value if isinstance(value, Decimal) and value.is_finite() else None

    def _unit(self, spelling):
        if spelling == '"':
            spelling = "inch"
        # Keep SI case distinctions (mHz != MHz). Only approved lower-case
        # aliases may be translated; do not lower-case arbitrary symbols.
        canonical = UNIT_MAP.get(spelling, spelling)
        if canonical.endswith("hz"):
            canonical = canonical[:-2].upper() + "Hz" if canonical.startswith(("m", "g")) else canonical[:-2] + "Hz"
        # Prefer exact Pint spellings, then approved aliases. A known commercial
        # alias must not be interpreted as a different physical quantity.
        if canonical != spelling:
            return self.ureg.Unit(canonical)
        return self.ureg.Unit(spelling)

    def parse(self, raw, *, field_name, target_unit, unit_hint=None, compound=True):
        if not isinstance(raw,str) or not isinstance(field_name,str) or not field_name.strip():
            return None
        if text_hygiene(field_name) in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS:
            return None
        text = unicodedata.normalize("NFKC", raw).strip()
        # Full-match each atom before attempting unit conversion.
        chunks = SEP.split(text)
        parts, separators = chunks[::2], chunks[1::2]
        if compound != (len(parts) > 1):
            return None
        if len(parts)>64 or len(text)>4096:
            return None
        atoms = [ATOM.fullmatch(part.strip()) for part in parts]
        if not all(atoms):
            return None
        spellings = [m.group("unit") for m in atoms]
        try:
            target = self._unit(target_unit)
            hint = self._unit(unit_hint) if unit_hint else None
            if hint is not None and hint.dimensionality != target.dimensionality:
                return None
            # A common suffix is allowed only for multiplication-like syntax,
            # never silently infer units across a semicolon list or mixed layout.
            shared_suffix = (
                len(parts)>1 and all(s!=";" for s in separators)
                and spellings[-1] is not None and all(s is None for s in spellings[:-1])
            )
            if any(s is None for s in spellings) and not (shared_suffix or hint is not None):
                return None
            values=[]
            for atom,spelling in zip(atoms,spellings):
                if spelling is not None:
                    # Compact single-letter symbols need independently supplied
                    # unit context; do not interpret an identifier such as 5G.
                    u = self._unit(spelling)
                    if len(spelling)==1 and not atom.group("gap") and spelling!='"' and hint!=u:
                        return None
                elif shared_suffix:
                    u = self._unit(spellings[-1])
                else:
                    u = hint
                # Pint defines CSS pixels as a conventional physical length.
                # A pixel count is not a measured physical length of a product.
                # This is a universal unit-domain boundary, not a field-name rule.
                if self._blocked(u, target):
                    return None
                if u.dimensionality != target.dimensionality or (not u.dimensionality and (self.number_type is not Fraction or u != target)):
                    return None
                number=self.number_type(atom.group("number").replace(",","."))
                converted=self._convert(number,u,target)
                if converted is None:
                    return None
                values.append(converted)
            return Measurement(raw,tuple(values),str(target))
        except (pint.errors.PintError, DecimalException, ValueError, TypeError, OverflowError):
            return None

from pint.errors import PintError

def explicit_units(parser, raw):
    parts=SEP.split(unicodedata.normalize("NFKC",raw).strip())[::2]
    atoms=[ATOM.fullmatch(x.strip()) for x in parts]
    if not all(atoms):
        return ()
    result=[]
    for a in atoms:
        spelling=a.group("unit")
        if not spelling:
            continue
        try:
            unit=parser._unit(spelling)
        except (PintError,ValueError,TypeError):
            return ()
        if not unit.dimensionality:
            return ()
        result.append(str(unit))
    return tuple(sorted(set(result)))
