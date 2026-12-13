"""Structured boolean and quantity value normalization."""
from dedup_engine.config.global_config import TRUE_VALUES, FALSE_VALUES
from .text import text_hygiene
from .quantity import normalize_quantity


def normalize_value(value):
    text = text_hygiene(value)
    if text in TRUE_VALUES:
        return "este", True
    if text in FALSE_VALUES:
        return "nu", True
    return normalize_quantity(value), False


