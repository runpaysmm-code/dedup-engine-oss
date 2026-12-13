"""Select title matches from learned patterns and preserve ambiguities."""
import re
from collections import defaultdict
from dedup_engine.config.global_config import NEGATIONS
from .tokenization import tokens


def extract_title_matches(title, automaton, patterns, suffixes, stats):
    matched = defaultdict(list)
    for left, right, pattern in automaton.search(title):
        if left > 0 and title[left - 1].isalnum():
            continue
        if right < len(title) and title[right].isalnum():
            continue
        previous = tokens(title[:left])[-4:]
        if set(previous) & NEGATIONS:
            continue
        for f, value in patterns[pattern]:
            matched[f].append((left, right, value, pattern))
    selected = []
    for f, entries in matched.items():
        entries.sort(key=lambda x: (-(x[1] - x[0]), x[0], x[2]))
        chosen = []
        for left, right, value, pattern in entries:
            shorter_overlap = any((left < r and right > l and (r - l > right - left) for l, r, _, _ in chosen))
            if shorter_overlap:
                continue
            chosen.append((left, right, value, pattern))
        for left, right, value, pattern in chosen:
            following = tokens(title[right:])
            if following and re.search('\\d', pattern) and (following[0] in suffixes[f]):
                stats['partial_matches_blocked'] += 1
                continue
            selected.append((f, left, right, value))
    ambiguous = set()
    for i, first in enumerate(selected):
        f1, l1, r1, v1 = first
        for j in range(i + 1, len(selected)):
            f2, l2, r2, v2 = selected[j]
            if l1 < r2 and l2 < r1:
                if f1 != f2 or v1 != v2:
                    ambiguous.update((i, j))
    result = defaultdict(set)
    for i, (f, left, right, value) in enumerate(selected):
        if i not in ambiguous:
            result[f].add(value)
        else:
            stats['ambiguous_title_matches'] += 1
    return result

