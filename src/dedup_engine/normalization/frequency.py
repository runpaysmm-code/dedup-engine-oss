"""Frequency."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from dedup_engine.config.global_config import (
    BRAND_SPEC_KEYS,
    MODEL_SPEC_KEYS,
    V11_FREQUENCY_UNITS,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.learning.compound_patterns import numeric_equivalent
from dedup_engine.normalization import text_hygiene


def parse_frequency(value):
    if not isinstance(value, (str, int, float)):
        return None
    value = unicodedata.normalize("NFKC", str(value)).strip()
    match = re.fullmatch(r"([+-]?\d+(?:[.,]\d+)?)\s*([^\W\d_]+)", value, flags=re.UNICODE)
    if not match:
        return None
    number, unit = match.groups()
    # Do not confuse milliHz with MHz.
    if unit == "mHz":
        return Decimal(number.replace(",", ".")) / 1000
    factor = V11_FREQUENCY_UNITS.get(unit.casefold())
    if factor is None:
        return None
    return Decimal(number.replace(",", ".")) * factor


def format_frequency(value):
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text} hz"


def equal_numeric(ctx: JobContext, f, x, y):
    return x == y or numeric_equivalent(ctx, f, x, y)


def original_frequency(record):
    if text_hygiene(record.get("raw_name") or "") in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS:
        return None, "identity_attribute"
    raw = record.get("raw_value")
    # Explicit original frequency value.
    result = parse_frequency(raw)
    if result is not None:
        return result, "explicit_raw_value"
    # Bare numeric value with explicit unit
    # in the original attribute name.
    if not isinstance(raw, (str, int, float)):
        return None, "unsupported_raw_value"
    raw_text = str(raw).strip()
    if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", raw_text):
        return None, "unverified_raw_unit"
    raw_name = str(record.get("raw_name") or "")
    units = set()
    for token in re.findall(r"[^\W\d_]+", raw_name, flags=re.UNICODE):
        if token == "mHz":
            continue
        if token.casefold() in V11_FREQUENCY_UNITS:
            units.add(token)
    if len(units) != 1:
        return None, "unverified_raw_unit"
    unit = next(iter(units))
    result = parse_frequency(f"{raw_text} {unit}")
    return result, "explicit_raw_name_unit"
