"""Contextual quantity normalization; not model-boundary learning."""
import re
import unicodedata
from decimal import Decimal

from dedup_engine.config.global_config import UNIT_MAP, STORAGE_TB_MAP, V11_FREQUENCY_UNITS
from .text import text_hygiene


UNITS = "|".join(
    re.escape(u)
    for u in sorted(UNIT_MAP, key=len, reverse=True)
)

NUM_UNIT_RE = re.compile(
    rf"(?<![\w.,+\-])(\d+(?:\.\d+)?)\s*"
    rf"({UNITS})(?!\w)"
)


def format_number(number):
    text = format(number, "f")

    if "." in text:
        text = text.rstrip("0").rstrip(".")

    return text


def convert_unit(match):
    return canonical_quantity(Decimal(match.group(1)), UNIT_MAP[match.group(2)])


def normalize_quantity(value, hint=None):
    raw = unicodedata.normalize('NFKC', str(value)).strip()
    text = text_hygiene(raw)
    text = re.sub(r"(?<![\d,])(\d+),(\d{1,2})(?![\d,])", r"\1.\2", text)
    text = re.sub(r"(?<=\d)\s*[×хx]\s*(?=\d)", "x", text)
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', text) and hint:
        text = f'{text} {hint}'
    if re.fullmatch(r'\d+(?:\.\d+)?\s*"', text):
        text = text.replace('"', ' inch').strip()
    match = re.fullmatch(r'([+-]?\d+(?:\.\d+)?)(\s*)([^\d\s].*?)', text)
    if not match:
        return text
    number, gap, spelling = match.groups()
    unit = UNIT_MAP.get(spelling)
    if unit is None:
        return text
    # Compact single-letter spelling is ambiguous without matching explicit attribute unit.
    if len(spelling) == 1 and not gap and hint != unit:
        return text
    # Case-sensitive SI prefixes must not be collapsed by lowercasing.
    if re.search(r'(?<![A-Za-z])mHz$', raw):
        return f'{format_number(Decimal(number) / 1000)} hz'
    return canonical_quantity(Decimal(number), unit)

def canonical_quantity(number, unit):
    number = Decimal(number)
    unit = UNIT_MAP.get(unit, unit)
    if unit == 'gb' and number in STORAGE_TB_MAP:
        number, unit = Decimal(STORAGE_TB_MAP[number]), 'tb'
    elif unit == 'mb' and number >= 1024 and number % 512 == 0:
        number, unit = number / 1024, 'gb'
        if number in STORAGE_TB_MAP:
            number, unit = Decimal(STORAGE_TB_MAP[number]), 'tb'
    elif unit in V11_FREQUENCY_UNITS:
        number, unit = number * Decimal(V11_FREQUENCY_UNITS[unit]), 'hz'
    elif unit == 'kg':
        number, unit = number * 1000, 'g'
    elif unit == 'cm':
        number, unit = number * 10, 'mm'
    elif unit == 'm':
        number, unit = number * 1000, 'mm'
    elif unit == 'kw':
        number, unit = number * 1000, 'w'
    return f'{format_number(number)} {unit}'

