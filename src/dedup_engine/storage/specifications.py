"""Parse original specification shapes without changing the input."""
import json


def parse_specs(value):
    if isinstance(value, dict) and "specifications" in value:
        value = value["specifications"]
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        return list(value.items())
    if isinstance(value, list):
        return [(s.get("name"), s.get("value")) for s in value if isinstance(s, dict)]
    return []

