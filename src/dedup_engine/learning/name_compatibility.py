"""Name compatibility."""

from __future__ import annotations

from dedup_engine.core.job_context import JobContext


def dominant_type(ctx: JobContext, f):
    profile = ctx.name_profiles[f]
    if not profile:
        return None
    kind, count = profile.most_common(1)[0]
    if count / sum(profile.values()) >= 0.7:
        return kind
    return None


def type_compatible(ctx: JobContext, f1, f2):
    bool_a = set(ctx.name_profiles[f1]) == {"boolean"}
    bool_b = set(ctx.name_profiles[f2]) == {"boolean"}
    if bool_a != bool_b:
        return False
    a = dominant_type(ctx, f1)
    b = dominant_type(ctx, f2)
    if a is None or b is None:
        return True
    if a == b:
        return True
    if a == "number" and b.startswith("unit:"):
        return True
    if b == "number" and a.startswith("unit:"):
        return True
    return False
