"""Candidate generation."""

from __future__ import annotations

import time
from collections import defaultdict

from dedup_engine.config.matching import BLOCKING_MIN_UNIT_PRODUCTS, BLOCKING_MODE
from dedup_engine.core.job_context import JobContext
from dedup_engine.learning.units import learn_blocking_units
from dedup_engine.matching.blocking import (
    blocking_normalized_tokens,
    generate_candidates_state,
)


def blocking_learn_units(ctx: JobContext):
    return learn_blocking_units(ctx.products, BLOCKING_MIN_UNIT_PRODUCTS)


def generate_blocking_candidates(ctx: JobContext):
    started = time.perf_counter()
    audit = ctx.report_dir is not None
    base = generate_candidates_state(ctx.products, collect_evidence=audit)
    learned, support, spellings, local = blocking_learn_units(ctx)
    token_map = {}
    changes = []
    for pid, p in enumerate(ctx.products):
        title = p.get("title") or ""
        tokens, events = blocking_normalized_tokens(title, learned[p["category_id"]], local[pid])
        token_map[pid] = tokens
        if audit and tokens != base["product_tokens"][pid]:
            changes.append(
                {
                    "pid": pid,
                    "title": title,
                    "base": sorted(base["product_tokens"][pid]),
                    "normalized": sorted(tokens),
                    "quantity_changes": events,
                }
            )
    del base["product_tokens"]
    norm = generate_candidates_state(ctx.products, token_map, collect_evidence=audit)
    bp = base["simple_candidate_pairs"]
    npairs = norm["simple_candidate_pairs"]
    union = bp | npairs
    selected = {"base": bp, "normalized": npairs, "combined": union}[BLOCKING_MODE]
    ctx.simple_candidate_pairs = selected
    ctx.neighbors = defaultdict(set)
    for a, b in selected:
        ctx.neighbors[a].add(b)
        ctx.neighbors[b].add(a)
    if not audit:
        return
    ctx.blocking_runs = {
        name: {"simple_pair_evidence": data["simple_pair_evidence"]}
        for name, data in (("base", base), ("normalized", norm))
    }
    ctx.blocking_audit = {
        "mode": BLOCKING_MODE,
        "base_pairs": len(bp),
        "normalized_pairs": len(npairs),
        "combined_pairs": len(union),
        "normalized_added": sorted(npairs - bp),
        "normalized_removed": sorted(bp - npairs),
        "learned_units": [
            {
                "category": cat,
                "unit": u,
                "products": len(support[cat, u]),
                "raw_spellings": sorted(spellings[cat, u]),
            }
            for cat, units in sorted(learned.items())
            for u in sorted(units)
        ],
        "changed_titles": changes,
        "base_blocking_seconds": base["processing_time"],
        "normalized_blocking_seconds": norm["processing_time"],
        "total_experiment_seconds": time.perf_counter() - started,
    }
    print(
        "BLOCKING:",
        {k: ctx.blocking_audit[k] for k in ("mode", "base_pairs", "normalized_pairs", "combined_pairs")},
        flush=True,
    )
    print("Normalized added:", len(npairs - bp), "removed:", len(bp - npairs), flush=True)
