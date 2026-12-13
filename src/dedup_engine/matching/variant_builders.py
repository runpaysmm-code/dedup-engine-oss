"""Variant builders."""

from __future__ import annotations

from dedup_engine.core.job_context import JobContext
from dedup_engine.learning.model_signatures import extend_models, model_signatures
from dedup_engine.learning.variant_profiles import (
    learn_variant_hierarchy,
    learn_variant_roles,
)
from dedup_engine.matching.value_aliases import wrap_alias_check
from dedup_engine.matching.variant_hierarchy import build_family_check


def build_model_check(ctx: JobContext, records, multi_filters, aliases):
    check, base = build_family_check(ctx, records, multi_filters, aliases)
    if ctx.comparison_options["model"]:
        model_signatures(ctx, base)
    if ctx.comparison_options["alias"]:
        check = wrap_alias_check(ctx, check, base, aliases)
    return check, base


def build_variant_check(ctx: JobContext, records, multi_filters, aliases):
    check, base = build_model_check(ctx, records, multi_filters, aliases)
    if ctx.variant_mode["model_extension"]:
        extend_models(ctx)
    if ctx.variant_mode["variant"]:
        if ctx.extended_variants:
            learn_variant_hierarchy(ctx, base, aliases)
        else:
            learn_variant_roles(ctx, base, aliases)
    return check, base
