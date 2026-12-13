"""Title prefixes."""

from __future__ import annotations

from collections import Counter, defaultdict

from dedup_engine.config.matching import (
    V6_COMMON_TOKEN_RATIO,
    V6_MIN_TOKEN_DOCUMENTS,
    V7_PREFIX_MIN_DOCUMENTS,
    V7_PREFIX_MIN_FAMILIES,
    V7_PREFIX_ROLE_RATIO,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_title_event
from dedup_engine.extraction.segmentation import lexical_tokens
from dedup_engine.learning.value_similarity import is_text_value
from dedup_engine.normalization import text_hygiene


def clean_fragments(
    ctx: JobContext,
    pid,
    f,
    fragments,
    targets,
    documents,
    store_common,
    families,
    family_members,
    raw_values,
):
    common = set(store_common.get((ctx.categories[pid], ctx.stores[pid]), set()))
    peers = set()
    for family in families.get(pid, set()):
        peers.update(family_members[family])
    peers.discard(pid)
    # Learn family-wide common words only when
    # the family contains observed variant diversity.
    observed_variants = set()
    for other in peers:
        observed_variants.update(raw_values.get(other, {}).get(f, set()))
    if len(peers) >= V6_MIN_TOKEN_DOCUMENTS and len(observed_variants) >= 2:
        counts = Counter(word for other in peers for word in documents[other])
        common.update(
            word
            for word, count in counts.items()
            if count >= V6_MIN_TOKEN_DOCUMENTS and count / len(peers) >= V6_COMMON_TOKEN_RATIO
        )
    # Preserve words that occur in actual
    # candidate values of the product family.
    protected = {word for value in targets if isinstance(value, str) for word in lexical_tokens(value)}
    common -= protected
    clean = sorted(
        {
            fragment
            for fragment in fragments
            if is_text_value(fragment) and not (set(lexical_tokens(fragment)) & common)
        }
    )
    removed = sorted(set(fragments) - set(clean))
    record_title_event(
        ctx,
        "FRAGMENT EXTRACTION",
        pid=pid,
        filter=f,
        family_peers=len(peers),
        observed_variants=sorted(observed_variants),
        common_tokens=sorted(common),
        removed=removed,
        retained=clean,
    )
    return clean


def build_prefix_profiles(ctx: JobContext, families):
    prefix_documents = defaultdict(set)
    prefix_families = defaultdict(set)
    before_counts = Counter()
    after_counts = Counter()
    for pid, entries in families.items():
        title = (text_hygiene(ctx.products[pid].get("title") or ""), False)[0]
        title_tokens = lexical_tokens(title)
        anchors = []
        for family in entries:
            if not isinstance(family, tuple) or len(family) < 2 or not isinstance(family[1], str):
                continue
            anchor = lexical_tokens(family[1])
            if not anchor:
                continue
            for index in range(len(title_tokens) - len(anchor) + 1):
                if title_tokens[index : index + len(anchor)] == anchor:
                    anchors.append((len(anchor), index, family))
        if not anchors:
            continue
        length, index, family = max(anchors, key=lambda item: (item[0], -item[1]))
        prefix = set(title_tokens[:index])
        suffix = set(title_tokens[index + length :])
        key = (ctx.categories[pid], ctx.stores[pid])
        for word in prefix:
            token_key = (*key, word)
            prefix_documents[token_key].add(pid)
            prefix_families[token_key].add(family)
            before_counts[token_key] += 1
        for word in suffix:
            after_counts[(*key, word)] += 1
    output = defaultdict(set)
    for token_key, documents in prefix_documents.items():
        cat, store, word = token_key
        family_count = len(prefix_families[token_key])
        before = before_counts[token_key]
        after = after_counts[token_key]
        ratio = before / max(1, before + after)
        if (
            len(documents) >= V7_PREFIX_MIN_DOCUMENTS
            and family_count >= V7_PREFIX_MIN_FAMILIES
            and ratio >= V7_PREFIX_ROLE_RATIO
        ):
            output[(cat, store)].add(word)
            ctx.prefix_audit["learned_prefixes"].append(
                {
                    "category": cat,
                    "store": store,
                    "token": word,
                    "documents": len(documents),
                    "families": family_count,
                    "prefix_ratio": ratio,
                }
            )
    return output


def clean_with_prefixes(
    ctx: JobContext,
    pid,
    f,
    fragments,
    targets,
    documents,
    store_common,
    families,
    family_members,
    raw_values,
):
    # Keep the existing V6 fragment extraction.

    clean = clean_fragments(
        ctx, pid, f, fragments, targets, documents, store_common, families, family_members, raw_values
    )
    if not clean:
        return clean
    if "profiles" not in ctx.prefix_cache:
        ctx.prefix_cache["profiles"] = build_prefix_profiles(ctx, families)
    profiles = ctx.prefix_cache["profiles"]
    prefix_tokens = set(profiles.get((ctx.categories[pid], ctx.stores[pid]), set()))
    # Protect words observed in actual values
    # of the filter being recovered.
    protected = {word for value in targets if isinstance(value, str) for word in lexical_tokens(value)}
    blocked = prefix_tokens - protected
    retained = sorted({fragment for fragment in clean if not (set(lexical_tokens(fragment)) & blocked)})
    removed = sorted(set(clean) - set(retained))
    # If no evidence remains, preserve V6 behavior.
    if not retained:
        retained = clean
        status = "fallback_to_v6"
    elif removed:
        status = "prefix_noise_removed"
    else:
        status = "unchanged"
    ctx.prefix_audit["fragments"].append(
        {
            "pid": pid,
            "title": ctx.products[pid].get("title"),
            "filter": f,
            "blocked_tokens": sorted(blocked),
            "protected_tokens": sorted(protected),
            "before": clean,
            "removed": removed,
            "after": retained,
            "status": status,
        }
    )
    return retained
