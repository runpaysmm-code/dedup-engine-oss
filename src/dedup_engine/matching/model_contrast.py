"""Model contrast."""

from __future__ import annotations

import re
from collections import defaultdict

from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event


def build_coverage_index(ctx: JobContext):
    attributes = defaultdict(set)
    for record in ctx.records:
        if record["boolean"]:
            continue
        if not record.get("value"):
            continue
        attributes[record["pid"]].add(record["filter"])
    return attributes


def model_contrast(ctx: JobContext, a, b):
    signatures = ctx.evidence.get("model_signatures", {})
    sa = signatures.get(a)
    sb = signatures.get(b)
    if not sa or not sb:
        return None
    if sa["filter"] != sb["filter"]:
        return None
    x = sa["anchor"]
    y = sb["anchor"]
    if x == y:
        return None
    numeric_contrast = (
        len(x) == len(y)
        and x[:-1] == y[:-1]
        and bool(re.search(r"\d", x[-1]))
        and bool(re.search(r"\d", y[-1]))
        and re.sub(r"\d+", "#", x[-1]) == re.sub(r"\d+", "#", y[-1])
    )
    # Example: Pro versus Pro Max.
    #
    # Only consider a suffix contrast when both
    # complete identifiers are known.
    shorter, longer = sorted((x, y), key=len)
    suffix_contrast = (
        len(longer) > len(shorter) and longer[: len(shorter)] == shorter and sa["known"] and sb["known"]
    )
    if not (numeric_contrast or suffix_contrast):
        return None
    stores_a = {ctx.stores[pid] for pid in sa["support"]}
    stores_b = {ctx.stores[pid] for pid in sb["support"]}
    shared_support = stores_a & stores_b
    confirmed = sa["known"] and sb["known"] and bool(shared_support)
    if confirmed:
        status = "confirmed_model_contrast"
    elif numeric_contrast and (sa["known"] or sb["known"]):
        status = "inferred_model_contrast_review"
    else:
        return None
    return {
        "filter": sa["filter"],
        "model_a": " ".join(x),
        "model_b": " ".join(y),
        "status": status,
        "shared_support_stores": sorted(shared_support),
        "known_a": sa["known"],
        "known_b": sb["known"],
    }


def review_model(ctx: JobContext, a, b, result):
    if not isinstance(result, dict):
        return result
    status = result.get("status")
    if status not in ("eligible", "variant_unresolved"):
        return result
    coverage, fa, fb, common = pair_coverage(ctx, a, b)
    event = {
        "pair": (a, b),
        "title_a": ctx.products[a].get("title"),
        "title_b": ctx.products[b].get("title"),
        "original_status": status,
        "coverage": coverage,
        "attributes_a": len(fa),
        "attributes_b": len(fb),
        "common": len(common),
        "score": result.get("score"),
        "ratio": result.get("ratio"),
        "only_a": sorted(fa - fb),
        "only_b": sorted(fb - fa),
    }
    ctx.evidence["coverage_data"].append(event)
    if ctx.comparison_options["model"]:
        contrast = (
            extended_model_contrast(ctx, a, b)
            if ctx.variant_mode["model_extension"]
            else model_contrast(ctx, a, b)
        )
        if contrast:
            record_event(ctx, "MODEL CONTRAST", **event, contrast=contrast)
            result = dict(result)
            if contrast["status"] == ("confirmed_model_contrast"):
                result["status"] = "hard_conflict"
                result["hard"] = list(result.get("hard", [])) + [
                    (
                        contrast["filter"],
                        contrast["model_a"],
                        contrast["model_b"],
                        "v8_confirmed_model_contrast",
                    )
                ]
            else:
                result["status"] = "model_review"
            return result
    threshold = ctx.comparison_options["coverage"]
    if threshold and coverage < threshold:
        record_event(ctx, "COVERAGE REVIEW", **event, threshold=threshold)
        result = dict(result)
        result["status"] = "coverage_review"
        return result
    return result


def pair_coverage(ctx: JobContext, a, b):
    attributes = ctx.evidence["attributes"]
    fa = attributes.get(a, set())
    fb = attributes.get(b, set())
    common = fa & fb
    denominator = min(len(fa), len(fb))
    coverage = len(common) / denominator if denominator else 0.0
    return coverage, fa, fb, common


def extended_model_contrast(ctx: JobContext, a, b):
    result = model_contrast(ctx, a, b)
    if result:
        return result
    if not ctx.variant_mode["model_extension"]:
        return None
    signatures = ctx.evidence.get("model_signatures", {})
    sa = signatures.get(a)
    sb = signatures.get(b)
    if not sa or not sb:
        return None
    if sa["filter"] != sb["filter"]:
        return None
    if not (sa.get("inferred_suffix") or sb.get("inferred_suffix")):
        return None
    x = sa["anchor"]
    y = sb["anchor"]
    short, long = sorted((x, y), key=len)
    if len(short) == len(long):
        return None
    if long[: len(short)] != short:
        return None
    return {
        "filter": sa["filter"],
        "model_a": " ".join(x),
        "model_b": " ".join(y),
        "status": "inferred_model_contrast_review",
        "reason": "learned_model_suffix",
        "shared_support_stores": [],
        "known_a": sa["known"],
        "known_b": sb["known"],
    }
