"""Soft conflicts."""

from __future__ import annotations

from dedup_engine.config.matching import IDF_SINGLE_CAP, MIN_RANK_GAP
from dedup_engine.core.job_context import JobContext
from dedup_engine.learning.compound_patterns import compound_equal


def normalize_soft_conflicts(ctx: JobContext, result, a, b):
    remaining = []
    for conflict in result["soft"]:
        f, x, y, penalty = conflict
        if isinstance(x, str) and isinstance(y, str) and compound_equal(ctx, f, x, y, a, b):
            result["penalty"] -= penalty
            ctx.compound_audit["compound_matches"].add((min(a, b), max(a, b), f, x, y, penalty))
        else:
            remaining.append(conflict)
    result["soft"] = remaining
    result["penalty"] = max(0.0, result["penalty"])


def adjust_ranking(ctx: JobContext, ranking, key, evaluations):
    if len(ranking) < 2:
        return ranking
    best_score, best_pid = ranking[0]
    first_pair = tuple(sorted((key[0], best_pid)))
    if evaluations[first_pair]["status"] != "eligible":
        return ranking
    retained = [ranking[0]]
    for score, pid in ranking[1:]:
        pair = tuple(sorted((key[0], pid)))
        candidate = evaluations[pair]
        if candidate["status"] != "variant_unresolved":
            retained.append((score, pid))
            continue
        unknown = candidate.get("variant_unknown", [])
        if not unknown:
            retained.append((score, pid))
            continue
        # An optimistic upper bound:
        # every unresolved filter becomes a match.
        possible_gain = len({item[0] for item in unknown}) * IDF_SINGLE_CAP
        optimistic_score = score + possible_gain
        if optimistic_score <= best_score - MIN_RANK_GAP:
            ctx.compound_audit["ranking_relaxations"].add(
                (key[0], best_pid, pid, best_score, optimistic_score)
            )
            continue
        retained.append((score, pid))
    return retained
