"""Ordered normalized compound syntax for matching; no component-role inference.

This is not the contextual physical parser. Accept only positive numeric
components with one optional explicit suffix, no implied unit conversion,
and no semicolon or mixed-unit interpretation.
"""
from decimal import Decimal, DecimalException
import re

_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)+)"
    r"(?:\s*([^\W\d_]+))?"
)


def parse_ordered_compound(value):
    if not isinstance(value, str) or len(value) > 4096:
        return None
    match = _PATTERN.fullmatch(value.strip().lower())
    if match is None:
        return None
    numbers, unit = match.groups()
    if unit == "x":
        return None  # dangling separator, not an explicit unit
    parts = numbers.split("x")
    if len(parts) > 64:
        return None
    try:
        shape = tuple(Decimal(part.strip()) for part in parts)
    except DecimalException:
        return None
    if any(not x.is_finite() or x <= 0 for x in shape):
        return None
    return shape, unit
