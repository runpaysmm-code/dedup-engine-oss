"""Attributes."""

from __future__ import annotations

from collections import defaultdict

from dedup_engine.config.matching import BOOL_TRUE


def new_attr():
    return {"present": defaultdict(list), "absent": defaultdict(list)}


def put_value(attrs, pid, f, value, source, raw=None, negative=False):
    attr = attrs[pid].setdefault(f, new_attr())
    direction = "absent" if negative else "present"
    attr[direction][value].append({"pid": pid, "source": source, "raw": raw})


def get_values(attr):
    present = set(attr["present"])
    absent = set(attr["absent"])
    if present - {BOOL_TRUE}:
        present.discard(BOOL_TRUE)
    return (present, absent)


def concrete(values):
    return values - {BOOL_TRUE}
