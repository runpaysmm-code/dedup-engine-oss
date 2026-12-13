"""Conservative post-dedup identity sidecar; never changes group membership."""
from collections import Counter, defaultdict
from dedup_engine.storage.specifications import parse_specs
from dedup_engine.extraction.identity import EngineV22


def adapt_offer(pid, product):
    specs = parse_specs(product)
    # The historical extractor accepts mappings. Conflicting duplicate raw keys
    # cannot safely be represented; abstain rather than discard evidence.
    attrs = {}
    conflict = False
    for key, value in specs:
        if not isinstance(key, str):
            continue
        if key in attrs and attrs[key] != value:
            conflict = True
        attrs[key] = value
    return {"id": pid, "title": product.get("title") or "",
            "category": product["category_id"], "store": product["store_id"],
            "attrs": attrs, "url_product": product.get("url_product")}, conflict


def enrich_catalog(products, canonical_groups, *, identity_engine=EngineV22):
    """Evaluator-only sidecar; use build_public_catalog for public runtime output."""
    groups = [sorted(group) for group in canonical_groups]
    assert all(groups)
    assert sorted(pid for group in groups for pid in group) == list(range(len(products)))
    adapted = [adapt_offer(pid, p) for pid, p in enumerate(products)]
    reference = [row for row, conflict in adapted if not conflict]
    engine = identity_engine(reference, reference)
    offers = {}
    for row, conflict in adapted:
        if conflict:
            offers[row["id"]] = {"brand": None, "model": None, "brand_candidate": None,
                                 "model_candidate": None, "brand_status": "BRAND_CONFLICT",
                                 "model_status": "RAW_ATTRIBUTE_CONFLICT", "filter_eligible": False,
                                 "hard_brand_guard": False, "original_model": None}
        else:
            offers[row["id"]] = engine.extract(row)
    canonicals = {}
    facets = {"brand": defaultdict(set), "model": defaultdict(set)}
    for members in groups:
        cid = min(members)
        observations = [offers[pid] for pid in members]
        conflict = any(o["brand_status"] == "BRAND_CONFLICT" for o in observations)
        brands = {o["brand"] for o in observations if o["filter_eligible"] and o["brand"]}
        candidates = {o["brand_candidate"] for o in observations if o["brand_candidate"]}
        brand = next(iter(brands)) if len(brands) == 1 and not conflict and not (candidates - brands) else None
        models = {o["model"] for o in observations if o["model"] and o["brand"] == brand and brand}
        model_candidates = {o["model_candidate"] for o in observations if o["model_candidate"]}
        model = next(iter(models)) if len(models) == 1 and not (model_candidates - models) and not any(o["model_status"] in {"MODEL_ATTRIBUTE_CONFLICT","RAW_ATTRIBUTE_CONFLICT","BRAND_CONFLICT"} for o in observations) else None
        canonicals[cid] = {"members": members, "brand": brand, "model": model,
                           "brand_candidates": sorted(candidates), "model_candidates": sorted(model_candidates),
                           "original_models": sorted({o["original_model"] for o in observations if o["original_model"]})}
        if brand:
            facets["brand"][brand].add(cid)
        if brand and model:
            facets["model"][(brand, model)].add(cid)
    return {"offers": offers, "canonical": canonicals,
            "filters": {"brand": {k: sorted(v) for k,v in sorted(facets["brand"].items())},
                        "model": [{"brand": b, "model": m, "canonical_ids": sorted(v)}
                                  for (b,m),v in sorted(facets["model"].items())]},
            "brand_status_counts": dict(Counter(o["brand_status"] for o in offers.values())),
            "model_status_counts": dict(Counter(o["model_status"] for o in offers.values()))}
