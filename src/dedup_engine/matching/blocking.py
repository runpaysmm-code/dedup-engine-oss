"""Original adaptive candidate generation and contextual token normalization."""

import math
import re
import time
from collections import defaultdict
from decimal import Decimal

from dedup_engine.config.matching import MAX_CANDIDATES, MEDIUM_TOKEN_DF, RARE_TOKEN_DF
from dedup_engine.normalization import format_number, text_hygiene

BLOCKING_QUANTITY_RE = re.compile(r"(?<![\w.,+\-])(\d+(?:[.,]\d+)?)\s*([^\W\d_]+)(?!\w)")


def blocking_base_tokens(title):
    return set(re.findall(r"[^\W_]+", text_hygiene(title)))


def blocking_normalized_tokens(title, units, local_quantities):
    # Preserve the original spelling semantics of the old lowercase tokenizer.
    # Decimal quantities are kept together rather than split at a decimal mark.
    text = text_hygiene(title)
    result = set()
    events = []
    last = 0
    for m in BLOCKING_QUANTITY_RE.finditer(text):
        number, unit = m.groups()
        if unit not in units:
            continue
        numeric = Decimal(number.replace(",", "."))
        # Require matching original attribute evidence for every suffix length.
        if (numeric, unit) not in local_quantities:
            continue
        result.update(blocking_base_tokens(text[last : m.start()]))
        normalized = format_number(numeric) + unit
        result.add(normalized)
        if m.group(0) != normalized:
            events.append((m.group(0), normalized))
        last = m.end()
    result.update(blocking_base_tokens(text[last:]))
    return result, events


def generate_candidates_state(products, token_map=None, *, collect_evidence=True):
    category_products = defaultdict(set)
    product_tokens = {}
    for pid, item in enumerate(products):
        category_products[item["category_id"]].add(pid)
        product_tokens[pid] = (
            set(token_map[pid])
            if token_map is not None
            else blocking_base_tokens(item.get("title") or "")
        )
    start = time.perf_counter()

    # ==================================================
    # 1. BUILD INVERTED INDEX
    # ==================================================

    simple_candidate_pairs = set()
    simple_pair_evidence = {}

    for category, product_ids in category_products.items():
        n = len(product_ids)

        index = defaultdict(set)

        for pid in sorted(product_ids):
            for token in product_tokens[pid]:
                index[token].add(pid)

        df = {token: len(ids) for token, ids in index.items()}

        idf = {token: math.log(n / count) for token, count in df.items()}

        rare_tokens = {token for token, count in df.items() if count <= RARE_TOKEN_DF}

        medium_tokens = {
            token for token, count in df.items() if RARE_TOKEN_DF < count <= MEDIUM_TOKEN_DF
        }

        ignored_tokens = {token for token, count in df.items() if count > MEDIUM_TOKEN_DF}

        local_pairs = set()

        # ==============================================
        # 2. ADAPTIVE SET INTERSECTION
        # ==============================================

        for pid in sorted(product_ids):
            shared_tokens = defaultdict(set)

            for token in sorted(product_tokens[pid]):
                if token in ignored_tokens:
                    continue

                for other in index[token]:
                    if other == pid:
                        continue

                    # Same-Store Guard
                    if products[pid]["store_id"] == products[other]["store_id"]:
                        continue

                    shared_tokens[other].add(token)

            rare_neighbors = set()
            ranked = []

            for other, common in shared_tokens.items():
                common_rare = common & rare_tokens
                common_medium = common & medium_tokens

                # One rare token is sufficient
                if common_rare:
                    rare_neighbors.add(other)

                # Otherwise require two medium tokens
                elif len(common_medium) < 2:
                    continue

                score = sum(idf[token] for token in sorted(common))

                ranked.append((other, score, common))

            ranked.sort(key=lambda x: (-x[1], x[0]))

            selected = {other for other, score, common in ranked[:MAX_CANDIDATES]}

            # Never discard rare-token candidates
            selected.update(rare_neighbors)

            for other, score, common in ranked:
                if other not in selected:
                    continue

                pair = tuple(sorted((pid, other)))

                local_pairs.add(pair)

                if collect_evidence:
                    simple_pair_evidence[pair] = {
                        "score": score,
                        "common_tokens": sorted(common),
                        "rare_tokens": sorted(common & rare_tokens),
                    }

        simple_candidate_pairs.update(local_pairs)

    for a, b in simple_candidate_pairs:
        assert a < b

        assert products[a]["store_id"] != products[b]["store_id"]

        assert products[a]["category_id"] == products[b]["category_id"]

    return {
        "product_tokens": product_tokens,
        "simple_candidate_pairs": simple_candidate_pairs,
        "simple_pair_evidence": simple_pair_evidence,
        "processing_time": time.perf_counter() - start,
    }
