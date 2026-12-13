"""Observed units."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal

from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import trace


def learn_title_units(ctx: JobContext):
    support = defaultdict(set)
    for r in ctx.records:
        raw = r.get("raw_value")
        if not isinstance(raw, str):
            continue
        m = re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?\s+([^\W\d_]+)", raw.strip())
        if m:
            support[m.group(1).casefold()].add(r["pid"])
    ctx.title_units.clear()
    ctx.title_units.update(u for u, ids in support.items() if len(ids) >= 2)
    trace("Observed unit candidates (audit only):", sorted(ctx.title_units))


def parse_unit(ctx: JobContext, unit):
    if unit not in ctx.parsed_units:
        try:
            ctx.parsed_units[unit] = ctx.ureg.parse_units(unit, case_sensitive=True)
        except Exception:
            ctx.parsed_units[unit] = None
    return ctx.parsed_units[unit]


def parse_quantity(ctx: JobContext, raw):
    if not isinstance(raw, str):
        return None
    text = unicodedata.normalize("NFKC", raw).strip()
    match = re.fullmatch(
        r"([+-]?\d+(?:[.,]\d+)?)"
        r"\s*([^\d\s].*?)",
        text,
    )
    if not match:
        return None
    number, unit = match.groups()
    unit = " ".join(unit.split())
    # Avoid identifiers and compound numeric values.
    if re.search(r"\d", unit):
        return None
    if not any(char.isalpha() for char in unit):
        return None
    number = Decimal(number.replace(",", "."))
    return {"number": number, "unit": unit, "parsed_unit": parse_unit(ctx, unit)}


def unit_relation(ctx: JobContext, source, target):
    if source == target:
        return None
    a = parse_unit(ctx, source)
    b = parse_unit(ctx, target)
    # Standard physical unit relationship.
    if a is not None and b is not None:
        try:
            if a.dimensionality == b.dimensionality:
                zero = ctx.ureg.Quantity(0, a).to(b).magnitude
                one = ctx.ureg.Quantity(1, a).to(b).magnitude
                two = ctx.ureg.Quantity(2, a).to(b).magnitude
                # Only multiplicative transformations.
                if not math.isclose(float(zero), 0, abs_tol=1e-12):
                    return None
                if not math.isclose(float(two), 2 * float(one), rel_tol=1e-9):
                    return None
                if math.isclose(float(one), 1.0, rel_tol=1e-12):
                    return None
                return {"type": "unit_scale_anomaly", "physical_factor": float(one)}
        except Exception:
            pass
    # Case ambiguity can only be learned
    # from independent contextual evidence.
    if source.casefold() == target.casefold() and b is not None:
        return {"type": "contextual_case_alias", "physical_factor": None}
    return None
