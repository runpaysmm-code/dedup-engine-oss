"""Stage state."""

from __future__ import annotations

from collections import Counter, defaultdict

from dedup_engine.core.job_context import JobContext


def reset_audits(ctx: JobContext):
    ctx.value_audit = {
        "new_value_pairs": {},
        "correlation_waivers": set(),
        "learned_correlations": [],
        "context_supported_pairs": 0,
    }
    ctx.compound_audit = {
        "title_recovery": {},
        "title_unresolved": {},
        "hierarchy_waivers": set(),
        "compound_matches": set(),
        "compound_patterns": {},
        "ranking_relaxations": set(),
    }
    ctx.similarity_audit = {
        "value_proposals": {},
        "title_recovered": {},
        "title_rejected": Counter(),
        "embedding_count": 0,
        "embedding_time": 0.0,
    }
    ctx.hierarchy_audit = {
        "family_recovery": {},
        "compound_recovery": {},
        "hierarchy_waivers": set(),
        "hierarchy_patterns": {},
        "filter_validation": [],
        "rejected": Counter(),
    }
    ctx.title_events = defaultdict(list)
    ctx.title_rejections = Counter()
    ctx.title_rankings = {}
    ctx.title_jobs = set()
    ctx.prefix_cache = {}
    ctx.prefix_audit = {
        "learned_prefixes": [],
        "fragments": [],
        "hierarchy_decisions": [],
        "hierarchy_completions": [],
        "hierarchy_mapping_count": 0,
        "filter_correction_applied": False,
    }


def reset_engine(ctx: JobContext):
    ctx.context_embeddings = {}
    ctx.filter_partitions, ctx.original_partitions = {}, {}
    (
        ctx.learned_plan,
        ctx.reference_filter_plan,
        ctx.strict_plan,
        ctx.extended_plan,
        ctx.equivalence_audit,
    ) = ([] for _ in range(5))
    ctx.title_units, ctx.filter_stage = set(), {"clean": False}
    ctx.stage = {
        "name": "",
        "numeric": False,
        "token": False,
        "clean": True,
        "validated_units": True,
        "plan": [],
    }
    ctx.mapping_trace, ctx.numeric_events = {}, defaultdict(list)
    ctx.unit_flags = {"pint": False, "repair": False}
    ctx.unit_rules, ctx.unit_profiles, ctx.unit_audit = {}, {}, []
    ctx.unit_corrections, ctx.unresolved_units = defaultdict(list), defaultdict(list)
    ctx.resolution_flags = {"compound": False, "token": False, "hierarchy": False, "recovery": False}
    ctx.resolution_stage = {"label": ""}
    ctx.hierarchy_events, ctx.hierarchy_exports = defaultdict(list), defaultdict(list)
