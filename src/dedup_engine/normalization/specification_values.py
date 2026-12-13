"""Specification values."""

from __future__ import annotations

import re
from decimal import Decimal

from dedup_engine.config.global_config import (
    EXTENDED_UNITS,
    FALSE_VALUES,
    TRUE_VALUES,
    UNIT_MAP,
)
from dedup_engine.config.matching import BARE_RE, UNIT_PATTERN
from dedup_engine.extraction.tokenization import tokens
from dedup_engine.normalization import (
    is_missing,
    normalize_quantity,
    split_value,
    text_hygiene,
)


def filter_unit(name):
    name = text_hygiene(name)
    hints = re.findall("\\(([^()]*)\\)", name)
    for hint in reversed(hints):
        hint = hint.strip()
        if hint in EXTENDED_UNITS:
            return EXTENDED_UNITS[hint]
    match = re.search(f"(?:\\s|/)(?:({UNIT_PATTERN}))$", name)
    if match:
        return EXTENDED_UNITS[match.group(1)]
    return None


def context_normalize(value, hint=None):
    text = text_hygiene(value)
    if text in TRUE_VALUES:
        return "este", True
    if text in FALSE_VALUES:
        return "nu", True
    return normalize_quantity(value, hint), False


def measurement(value):
    # A normalized quantity has a separator; compact identifiers are not guessed.
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s+([^\d\s].*?)", value)
    if match and match.group(2) in UNIT_MAP:
        return Decimal(match.group(1)), UNIT_MAP[match.group(2)]
    if BARE_RE.fullmatch(value):
        return Decimal(value), None
    return None


def dynamic_signature(text):
    return tuple((Decimal(number) for number in re.findall("\\d+(?:\\.\\d+)?", text)))


def identifier_key(text):
    return "".join(tokens(text))


def value_type(value, boolean=False):
    if boolean:
        return "boolean"
    measure = measurement(value)
    if measure is not None:
        return "number" if measure[1] is None else f"unit:{measure[1]}"
    if re.fullmatch("\\d+(?:\\.\\d+)?(?:x\\d+(?:\\.\\d+)?)+(?:\\s+\\w+)?", value):
        return "compound"
    if re.search("\\d", value):
        return "identifier"
    return "text"


def annotation_base(text):
    return text


def adaptive_split(value, hint):
    parts, is_list = split_value(value)
    return [context_normalize(part, hint) for part in parts if not is_missing(part)], is_list
