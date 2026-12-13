"""Learn suffix and short-value evidence from the catalog."""
import re
from collections import defaultdict
from dedup_engine.extraction.tokenization import tokens
from dedup_engine.normalization.text import text_hygiene


def learn_suffix_tokens(patterns):
    by_filter = defaultdict(set)
    for pattern, destinations in patterns.items():
        for f, value in destinations:
            by_filter[f].add(tuple(tokens(pattern)))
    suffixes = defaultdict(set)
    for f, sequences in by_filter.items():
        for sequence in sequences:
            for i in range(1, len(sequence)):
                prefix = sequence[:i]
                if prefix not in sequences:
                    continue
                if not any((re.search('\\d', token) for token in prefix)):
                    continue
                following = sequence[i]
                if not following.isdigit():
                    suffixes[f].add(following)
    return suffixes

def learn_short_patterns(records, aliases, products):
    support = defaultdict(set)
    owners = defaultdict(set)
    for r in records:
        if r['boolean']:
            continue
        f, value = (r['filter'], r['value'])
        if len(value) > 2 or not value or (not any((c.isalpha() for c in value))):
            continue
        if (f, value) not in aliases:
            continue
        owners[f[0], value].add(f)
        title = text_hygiene(products[r['pid']].get('title') or '')
        if re.search('(?<!\\w)' + re.escape(value) + '(?!\\w)', title):
            support[f, value].add(r['pid'])
    return frozenset(((f, v) for (f, v), ids in support.items() if len(ids) >= 2 and len(owners[f[0], v]) == 1))

