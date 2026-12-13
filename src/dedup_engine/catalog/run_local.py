"""Run-local public identity projection. No external registry or learned-state I/O."""
from collections import Counter, defaultdict
from dedup_engine.storage.specifications import parse_specs
from dedup_engine.extraction.identity.v2 import key, KEYS, valid
from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok, find
from dedup_engine.extraction.identity.brand_evidence import BrandEvidenceSnapshot


def _adapt(pid, product):
    # Inspect all raw identity observations before collapsing duplicate keys.
    attrs = defaultdict(list)
    for k, v in parse_specs(product):
        if isinstance(k, str):
            attrs[k].append(v)
    identities = {}
    for kind in ("brand", "model"):
        observations = [(k, v) for k, values in attrs.items()
                        if key(k) in KEYS[kind] for v in values if valid(v, kind)]
        values = {key(v) for _, v in observations}
        identities[kind] = (next(iter(values)) if len(values) == 1 else None, len(values) > 1)
        identities[kind+"_values"] = frozenset(values)
    row = {"id": pid, "title": product.get("title") or "",
           "category": product.get("category_id"), "store": product.get("store_id"),
           "url_product": product.get("url_product"),
           "attrs": {k: values[0] for k, values in attrs.items()
                     if all(v == values[0] for v in values)}}
    return row, identities


def _partition(groups, count):
    groups = [sorted(g) for g in groups]
    if any(not g for g in groups):
        raise ValueError("Empty canonical group")
    ids = [pid for g in groups for pid in g]
    if any(type(pid) is not int for pid in ids) or sorted(ids) != list(range(count)):
        raise ValueError("Canonical groups must partition the offers exactly")
    return sorted(groups)


def _verified_model(row, model, model_conflict, brand):
    if not brand or not model or model_conflict:
        return None
    if tok(model) == tok(brand) or len(find(tok(row["title"]), tok(model))) != 1:
        return None
    return model


def _identity(row, identities, snapshot, blocked):
    explicit, conflict = identities["brand"]
    model, model_conflict = identities["model"]
    proposal = snapshot.slots.propose(row)
    ev = snapshot.validate(row)
    brand, candidate, status = None, None, "NO_BRAND"
    reason = "no_supported_identity"
    if conflict:
        status, reason = "BRAND_CONFLICT", "contradictory_original_brands"
    elif explicit:
        # A strongly supported competing title slot or recognized URL
        # contradiction is negative evidence, not an alternate brand label.
        p = tok(proposal.candidate or "")
        b = tok(explicit)
        competitor = (proposal.reason in {"cross_store_slot_candidate", "structural_family_candidate"}
                      and p and b[:len(p)] != p)
        url_conflict = (ev.grade == "representation_disagreement" and p == b)
        if competitor or url_conflict:
            status, reason = "BRAND_CONFLICT", "competing_title_or_url_evidence"
        else:
            brand, status, reason = explicit, "BRAND_CONFIRMED", "original_brand_attribute"
    elif ev.filter_eligible and (row["category"], tok(ev.candidate)) not in blocked:
        brand, status, reason = ev.candidate, "BRAND_HIGH_CONFIDENCE", ev.grade
    elif proposal.candidate:
        candidate, status, reason = proposal.candidate, "BRAND_CANDIDATE", ev.grade
    # A title-derived model is never public in this conservative path.
    # Require an unambiguous original Model plus unique title occurrence.
    verified_model = _verified_model(row, model, model_conflict, brand)
    return {"brand": brand, "brand_candidate": candidate, "brand_status": status,
            "model": verified_model, "original_model": model,
            "model_conflict": model_conflict, "brand_reason": reason}


def _project(groups, offers):
    products = []
    brand_facets, model_facets = defaultdict(list), defaultdict(list)
    for members in groups:
        observations = [offers[pid] for pid in members]
        cid = min(members)
        brands = {o["brand"] for o in observations if o["brand"]}
        candidates = {o["brand_candidate"] for o in observations if o["brand_candidate"]}
        conflict = any(o["brand_status"] == "BRAND_CONFLICT" for o in observations)
        brand = next(iter(brands)) if len(brands) == 1 and not conflict and not (candidates-brands) else None
        models = {o["model"] for o in observations if o["model"] and o["brand"] == brand}
        raw_models = {o["original_model"] for o in observations if o["original_model"]}
        model = next(iter(models)) if brand and len(models) == 1 and not (raw_models-models) and not any(o["model_conflict"] for o in observations) else None
        product = {"id": cid, "members": members}
        if brand:
            product["brand"] = brand
            brand_facets[brand].append(cid)
        if brand and model:
            product["model"] = model
            model_facets[brand,model].append(cid)
        products.append(product)
    return {"products": products,
            "filters": {"brand": {k: v for k,v in sorted(brand_facets.items())},
                        "model": [{"brand": b, "model": m, "canonical_ids": ids}
                                  for (b,m),ids in sorted(model_facets.items())]}}


def _build_catalog(products, canonical_groups, *, use_reference_fallback=False, identity_review=False, adaptive_cascade=False):
    """One job, one fresh snapshot; return final identity labels only.

    Raw products remain owned by the caller. No learned evidence or candidate
    values are returned or saved. The API accepts no registry/reference/engine.
    """
    groups = _partition(canonical_groups, len(products))
    adapted = [_adapt(pid, p) for pid,p in enumerate(products)]
    # Conflicting Brand fields cannot seed or corroborate a learned identity.
    # Model conflict never excludes a row from Brand learning.
    reference = [row for row, fields in adapted if not fields["brand"][1]]
    snapshot = None
    offers = None
    blocked = set()
    try:
        snapshot = BrandEvidenceSnapshot(reference)
        for row, fields in adapted:
            if fields["brand"][1]:
                blocked.update((row["category"], tok(b)) for b in fields["brand_values"])
                p = snapshot.slots.propose(row)
                if p.candidate:
                    blocked.add((row["category"], tok(p.candidate)))
        offers = [_identity(row, fields, snapshot, blocked) for row,fields in adapted]
        base = _project(groups, offers)
        if not use_reference_fallback:
            if identity_review:
                from dedup_engine.catalog.identity_review import attach_identity_review
                return attach_identity_review(base, adapted, offers, snapshot, adaptive_cascade=adaptive_cascade)
            return base, {}
        from dedup_engine.extraction.identity.reference_fallback import ReferenceFallback
        fallback = ReferenceFallback(adapted, offers)
        candidate = []
        counts = Counter()
        for (row, fields), old in zip(adapted, offers, strict=True):
            brand, reason = fallback.propose(row, fields, old)
            counts[reason] += 1
            if brand and (row["category"], tok(brand)) not in blocked:
                candidate.append({**old, "brand": brand, "brand_candidate": None,
                                  "brand_status": "BRAND_HIGH_CONFIDENCE", "brand_reason": reason,
                                  "model": _verified_model(row, fields["model"][0],
                                                           fields["model"][1], brand)})
                counts["new_eligible_offers"] += 1
            else:
                candidate.append(old)
        out = _project(groups, candidate)
        diagnostics = {"baseline_status": dict(Counter(o["brand_status"] for o in offers)),
                     "candidate_status": dict(Counter(o["brand_status"] for o in candidate)),
                     "fallback_decisions": dict(counts),
                     "reference_brands": len(fallback.brands),
                     "baseline_public_brand": sum("brand" in p for p in base["products"]),
                     "candidate_public_brand": sum("brand" in p for p in out["products"]),
                     "baseline_public_model": sum("model" in p for p in base["products"]),
                     "candidate_public_model": sum("model" in p for p in out["products"])}
        if identity_review:
            from dedup_engine.catalog.identity_review import attach_identity_review
            out, identity_counts = attach_identity_review(out, adapted, candidate, snapshot, adaptive_cascade=adaptive_cascade)
            diagnostics["identity_review"] = identity_counts
        return out, diagnostics
    finally:
        # Clear owning references even on exceptions. No process-global state.
        snapshot = None
        if offers is not None:
            offers.clear()
        blocked.clear()
        reference.clear()
        adapted.clear()



def build_public_catalog(products, canonical_groups):
    """Default conservative identity projection; no external learned inputs."""
    return _build_catalog(products, canonical_groups)[0]


def build_public_catalog_with_reference_fallback(products, canonical_groups):
    """Opt-in current-job structured reference extension; counts only for audit."""
    return _build_catalog(products, canonical_groups, use_reference_fallback=True)



def build_catalog_with_identity_review(products, canonical_groups, *, adaptive_cascade=False):
    """Validated structured fallback plus diagnostic-only cold-start/model candidates."""
    return _build_catalog(products, canonical_groups, use_reference_fallback=True, identity_review=True, adaptive_cascade=adaptive_cascade)
