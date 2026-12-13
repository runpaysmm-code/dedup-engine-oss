"""Select reciprocal winners with the historical score gap and eligibility rules."""

from collections import defaultdict


def build_rankings(evaluations, stores):
    rankings = defaultdict(list)
    for (a, b), result in evaluations.items():
        if result["status"] in {"eligible", "variant_unresolved"}:
            rankings[a, stores[b]].append((result["score"], b))
            rankings[b, stores[a]].append((result["score"], a))
    return rankings


def select_mutual_pairs(rankings, evaluations, pairs, stores, stats, v3_adjust_ranking, MIN_RANK_GAP, RELATIVE_RANK_GAP):
    winners = {}
    ambiguous = set()
    for key, ranking in rankings.items():
        ranking.sort(key=lambda x: (-x[0], x[1]))
        ranking = v3_adjust_ranking(ranking, key, evaluations)
        best_score, best_pid = ranking[0]
        best_pair = tuple(sorted((key[0], best_pid)))
        if evaluations[best_pair]['status'] != 'eligible':
            ambiguous.add(key[0])
            stats['variant_ranking_unresolved'] += 1
            continue
        second_score = ranking[1][0] if len(ranking) > 1 else None
        required_gap = max(MIN_RANK_GAP, RELATIVE_RANK_GAP * best_score)
        gap = best_score - second_score if second_score is not None else float('inf')
        if gap < required_gap:
            ambiguous.add(key[0])
            stats['ranking_ambiguity'] += 1
            continue
        winners[key] = {'pid': best_pid, 'score': best_score, 'gap': gap}
    mutual_pairs = set()
    for a, b in sorted(pairs):
        wa = winners.get((a, stores[b]))
        wb = winners.get((b, stores[a]))
        if wa and wb and (wa['pid'] == b) and (wb['pid'] == a):
            mutual_pairs.add((a, b))
    stats['mutual_best_pairs'] = len(mutual_pairs)
    return mutual_pairs, ambiguous
