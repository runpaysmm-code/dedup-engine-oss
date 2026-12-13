"""Model signatures."""

from __future__ import annotations

import re
from collections import defaultdict

from dedup_engine.config.matching import (
    V8_MODEL_MIN_ANCHORS,
    V10_MODEL_MIN_SUFFIX_FAMILIES,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import record_event
from dedup_engine.extraction.segmentation import contains_tokens, normalized_tokens


def model_signatures(ctx: JobContext, base):
    families = base.product_families
    raw = base.raw_values
    # Identify which original attributes correspond
    # to independently learned family anchors.
    support = defaultdict(lambda: defaultdict(set))
    for pid, entries in families.items():
        for family in entries:
            if not isinstance(family, tuple) or len(family) < 2 or not isinstance(family[1], str):
                continue
            anchor = normalized_tokens(family[1])
            for f, values in raw.get(pid, {}).items():
                if len(values) != 1:
                    continue
                value = next(iter(values))
                if not isinstance(value, str):
                    continue
                if normalized_tokens(value) == anchor:
                    support[f][anchor].add(pid)
    by_category = defaultdict(list)
    for f, anchors in support.items():
        if len(anchors) >= V8_MODEL_MIN_ANCHORS:
            by_category[f[0]].append((len(anchors), f))
    selected_filters = {}
    for cat, options in by_category.items():
        options.sort(reverse=True)
        # Do not choose between equally supported
        # model-like attributes automatically.
        if len(options) > 1 and options[0][0] == options[1][0]:
            continue
        selected_filters[cat] = options[0][1]
    catalog = defaultdict(lambda: defaultdict(set))
    titles = {pid: normalized_tokens(item.get("title") or "") for pid, item in enumerate(ctx.products)}
    # Learn identifiers from original specifications
    # confirmed by the original product title.
    for pid in range(len(ctx.products)):
        f = selected_filters.get(ctx.categories[pid])
        if f is None:
            continue
        values = raw.get(pid, {}).get(f, set())
        if len(values) != 1:
            continue
        value = next(iter(values))
        if not isinstance(value, str):
            continue
        anchor = normalized_tokens(value)
        if len(anchor) >= 2 and contains_tokens(titles[pid], anchor):
            catalog[f][anchor].add(pid)
    # Learn model-token structures dynamically.
    #
    # Example:
    # galaxy a17, galaxy a27, galaxy a37
    # -> prefix=("galaxy",), shape="a#"
    templates = defaultdict(set)
    for f, anchors in catalog.items():
        for anchor in anchors:
            last = anchor[-1]
            if not re.search(r"\d", last):
                continue
            shape = re.sub(r"\d+", "#", last)
            templates[(f, anchor[:-1], shape)].add(anchor)
    templates = {
        key: anchors for key, anchors in templates.items() if len(anchors) >= V8_MODEL_MIN_ANCHORS
    }
    signatures = {}
    for pid, title in titles.items():
        f = selected_filters.get(ctx.categories[pid])
        if f is None:
            continue
        known = [anchor for anchor in catalog[f] if contains_tokens(title, anchor)]
        raw_anchors = {
            normalized_tokens(value)
            for value in raw.get(pid, {}).get(f, set())
            if isinstance(value, str)
        }
        if known:
            max_length = max(map(len, known))
            longest = {anchor for anchor in known if len(anchor) == max_length}
            if len(longest) != 1:
                continue
            anchor = next(iter(longest))
            if raw_anchors and raw_anchors != {anchor}:
                continue
            signatures[pid] = {
                "filter": f,
                "anchor": anchor,
                "known": True,
                "raw_confirmed": anchor in raw_anchors,
                "support": sorted(catalog[f][anchor]),
            }
            continue
        # Try a previously unseen identifier using
        # a learned model-token structure.
        proposals = set()
        for (template_filter, prefix, shape), examples in templates.items():
            if template_filter != f:
                continue
            length = len(prefix)
            for index in range(len(title) - length):
                if title[index : index + length] != prefix:
                    continue
                token = title[index + length]
                if re.sub(r"\d+", "#", token) != shape:
                    continue
                proposals.add(prefix + (token,))
        if len(proposals) != 1:
            continue
        anchor = next(iter(proposals))
        if raw_anchors and raw_anchors != {anchor}:
            continue
        signatures[pid] = {
            "filter": f,
            "anchor": anchor,
            "known": False,
            "raw_confirmed": anchor in raw_anchors,
            "support": [],
        }
    ctx.evidence["model_catalog"] = catalog
    ctx.evidence["model_signatures"] = signatures
    record_event(
        ctx,
        "MODEL LEARNING",
        selected_filters=selected_filters,
        known_anchors=sum(len(values) for values in catalog.values()),
        templates={str(key): sorted(values) for key, values in templates.items()},
        recognized_products=len(signatures),
    )
    for pid, data in signatures.items():
        record_event(ctx, "MODEL SIGNATURE", pid=pid, title=ctx.products[pid].get("title"), **data)


def extend_models(ctx: JobContext):
    signatures = ctx.evidence.get("model_signatures", {})
    suffix_patterns = defaultdict(set)
    for item in signatures.values():
        if not item["known"]:
            continue
        anchor = item["anchor"]
        numeric = [i for i, token in enumerate(anchor) if re.search(r"\d", token)]
        if not numeric:
            continue
        index = numeric[-1]
        if index == len(anchor) - 1:
            continue
        suffix = anchor[index + 1 :]
        if not all(token.isalpha() for token in suffix):
            continue
        shape = re.sub(r"\d+", "#", anchor[index])
        key = (item["filter"], anchor[:index], shape, suffix)
        suffix_patterns[key].add(anchor[: index + 1])
    learned = {
        key: support
        for key, support in suffix_patterns.items()
        if len(support) >= V10_MODEL_MIN_SUFFIX_FAMILIES
    }
    for pid, item in list(signatures.items()):
        if not item["known"]:
            continue
        if item["raw_confirmed"]:
            continue
        anchor = item["anchor"]
        if not anchor:
            continue
        if not re.search(r"\d", anchor[-1]):
            continue
        shape = re.sub(r"\d+", "#", anchor[-1])
        title = normalized_tokens(ctx.products[pid]["title"])
        extensions = []
        for (f, prefix, pattern, suffix), support in learned.items():
            if f != item["filter"]:
                continue
            if prefix != anchor[:-1]:
                continue
            if pattern != shape:
                continue
            extended = anchor + suffix
            if not contains_tokens(title, extended):
                continue
            extensions.append((extended, sorted(support)))
        if not extensions:
            continue
        longest = max(len(anchor) for anchor, support in extensions)
        best = [(anchor, support) for anchor, support in extensions if len(anchor) == longest]
        if len(best) != 1:
            continue
        extended, support = best[0]
        record_event(
            ctx,
            "V10 MODEL SUFFIX",
            pid=pid,
            title=ctx.products[pid]["title"],
            old_anchor=item["anchor"],
            proposed_anchor=extended,
            independent_models=support,
        )
        signatures[pid] = {
            **item,
            "anchor": extended,
            "known": False,
            "raw_confirmed": False,
            "support": [],
            "inferred_suffix": True,
        }
    record_event(
        ctx,
        "V10 MODEL SUFFIX LEARNING",
        patterns={str(key): sorted(values) for key, values in learned.items()},
    )
