"""Post-matching identity diagnostics; no promotion from structural evidence.

Candidates are final per-offer review outputs, not a reusable learned dictionary.
The same observation can describe a brand or a product family; title and URL
agreement plus Model anchoring cannot establish that missing semantic role.
"""
from collections import Counter, defaultdict
from types import MappingProxyType

from dedup_engine.catalog.candidate_evidence import candidate_evidence
from dedup_engine.extraction.identity.numeric_model_boundary import AdaptiveModelDiscovery
from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok, find


def _cold_start_evidence(adapted, decisions, snapshot):
    """Freeze scoped structural evidence; only direct Model anchors count."""
    support = defaultdict(set)
    proposals = []
    for (row, fields), decision in zip(adapted, decisions, strict=True):
        proposal = snapshot.slots.propose(row)
        ev = snapshot.validate(row)
        name = decision["brand"] or decision["brand_candidate"]
        model = fields["model"][0]
        title = tok(row["title"])
        direct = bool(name and proposal.candidate == name and
                      proposal.reason == "cross_store_slot_candidate" and
                      ev.grade in {"direct_representation_corroborated",
                                   "structured_reference_corroborated"})
        anchor = bool(direct and model and not fields["model"][1] and
                      find(title, tok(model)) == [len(proposal.prefix) + len(tok(name))])
        if anchor and decision["brand_status"] != "BRAND_CONFLICT" and row["store"] is not None:
            support[row["category"], name].add((row["store"], tok(model)))
        proposals.append((proposal.reason, ev.grade, anchor))
    frozen = MappingProxyType({k:frozenset(v) for k,v in support.items()})
    return frozen, tuple(proposals)


def _model_review(row, fields, decision, discovery):
    brand = decision["brand"] or decision["brand_candidate"]
    if fields["model"][1]:
        return None, "MODEL_CONFLICT", "contradictory_original_models"
    if decision["brand_status"] == "BRAND_CONFLICT":
        return None, "MODEL_BLOCKED_BY_BRAND", "brand_conflict"
    if not brand:
        return None, "MODEL_BLOCKED_BY_BRAND", "no_brand_evidence"
    if decision["model"]:
        return None, "MODEL_CONFIRMED", "original_model_unique_in_title"
    original = fields["model"][0]
    if original:
        if tok(original) != tok(brand) and len(find(tok(row["title"]), tok(original))) == 1:
            return original, "MODEL_CANDIDATE", "original_model_without_public_brand"
        return None, "MODEL_UNRESOLVED", "original_model_not_unique_in_title"
    if discovery is None:
        return None, "MODEL_UNRESOLVED", "no_model_evidence"
    inferred = discovery.extract(row)
    inferred_brand = inferred.get("brand") or inferred.get("brand_candidate")
    candidate = inferred.get("model") or inferred.get("model_candidate")
    if (not candidate or tok(inferred_brand or "") != tok(brand) or
            tok(candidate) == tok(brand) or len(find(tok(row["title"]), tok(candidate))) != 1):
        return None, "MODEL_UNRESOLVED", "no_unique_brand_aligned_model_span"
    return candidate, "MODEL_CANDIDATE", inferred.get("numeric_boundary_reason") or inferred.get("model_status") or "title_model_candidate"


def attach_identity_review(public, adapted, decisions, snapshot, *, adaptive_cascade=False):
    """Attach only per-product evidence and counters, never mutable learning state."""
    support, proposals = _cold_start_evidence(adapted, decisions, snapshot)
    candidate_reviews = candidate_evidence(adapted, decisions)
    review_decisions = tuple(d for d, _ in candidate_reviews)
    training = [row for (row, fields), decision in zip(adapted, decisions, strict=True)
                if not fields["brand"][1] and not fields["model"][1]
                and decision["brand_status"] != "BRAND_CONFLICT"]
    discovery = AdaptiveModelDiscovery(training) if training and any(
        not fields["model"][0] and not fields["model"][1] and
        (d["brand"] or d["brand_candidate"]) and d["brand_status"] != "BRAND_CONFLICT"
        for (_, fields), d in zip(adapted, review_decisions, strict=True)) else None
    observations = []
    counters = Counter()
    for (row, fields), (decision, extra), (reason, grade, anchor) in zip(
            adapted, candidate_reviews, proposals, strict=True):
        candidate, model_status, model_reason = _model_review(row, fields, decision, discovery)
        if extra["resolution"] == "ambiguous" and not fields["model"][0] and not fields["model"][1]:
            candidate, model_status, model_reason = None, "MODEL_UNRESOLVED", "brand_candidate_disagreement"
        name = decision["brand"] or decision["brand_candidate"]
        anchors = support.get((row["category"], name), frozenset())
        evidence = {"offer_id": row["id"], "store_id": row["store"],
                    "brand_status": decision["brand_status"], "brand": decision["brand"],
                    "brand_candidate": decision["brand_candidate"], "brand_reason": decision["brand_reason"],
                    "structural_slot_reason": reason,
                    "brand_representation": grade, "model_anchor_corroborates_slot": anchor,
                    "supporting_model_anchors": len({m for _,m in anchors}),
                    "supporting_anchor_stores": len({s for s,_ in anchors}),
                    "original_brand_values": sorted(fields["brand_values"]),
                    "original_model_values": sorted(fields["model_values"]),
                    "candidate_evidence": extra,
                    "model_status": model_status, "model": decision["model"],
                    "model_candidate": candidate, "model_reason": model_reason}
        observations.append(evidence)
        counters["offer_"+decision["brand_status"]] += 1
        counters["offer_"+model_status] += 1
        counters["representation_"+grade] += 1
        counters["candidate_resolution_"+extra["resolution"]] += 1
        for tag in extra["review_tags"]:
            counters["candidate_review_"+tag] += 1
        if anchor:
            counters["direct_model_anchor_offers"] += 1
        if candidate and not fields["model"][0]:
            counters["title_model_candidates"] += 1
        if model_reason == "numeric_attribute_boundary":
            counters["numeric_boundary_candidates"] += 1
    if adaptive_cascade:
        from dedup_engine.extraction.identity.adaptive_brand_cascade import evaluate_cascade, aligned_model_candidate
        cascade = evaluate_cascade(adapted, observations)
        from dedup_engine.extraction.identity.model_tail_fallback import ModelTailSnapshot
        tail_snapshot = None
        for (row,fields), obs, decision in zip(adapted,observations,cascade,strict=True):
            brand = decision["brand_candidate"]
            model, reason = aligned_model_candidate(row,fields,obs,brand)
            if model is None and reason == "no_aligned_model_evidence":
                if tail_snapshot is None:
                    tail_snapshot = ModelTailSnapshot(adapted, observations, cascade)
                model, reason = tail_snapshot.propose(row, fields, obs, brand)
                counters["adaptive_model_tail_" + reason] += 1
            obs["adaptive_identity_review"] = {**decision, "model_candidate":model,
                                               "model_reason":reason, "public_eligible":False}
            counters["adaptive_brand_path_"+decision["path"]] += 1
            counters["adaptive_brand_candidates"] += bool(brand)
            counters["adaptive_model_candidates"] += bool(model)
    if adaptive_cascade:
        from dedup_engine.catalog.model_reference_review import brand_anchor_counts, brand_public_reason, review_model_reference
        role_anchors = brand_anchor_counts(adapted, observations)
        for (row, fields), obs in zip(adapted, observations, strict=True):
            reason = brand_public_reason(row, obs, role_anchors)
            obs["adaptive_identity_review"]["public_brand_reason"] = reason
            counters["adaptive_public_brand_" + reason] += 1
    for item in public["products"]:
        obs = [observations[i] for i in item["members"]]
        brands = {o["brand"] for o in obs if o["brand"]}
        candidates = {o["brand_candidate"] for o in obs if o["brand_candidate"]}
        model_candidates = {o["model_candidate"] for o in obs if o["model_candidate"]}
        originals = {v for o in obs for v in o["original_model_values"]}
        tags = {tag for o in obs for tag in o["candidate_evidence"]["review_tags"]}
        alternatives = {v for o in obs for v in o["candidate_evidence"]["alternatives"]}
        if "brand" in item:
            brand_status = "BRAND_CONFIRMED" if any(o["brand_status"] == "BRAND_CONFIRMED" and o["brand"] == item["brand"] for o in obs) else "BRAND_HIGH_CONFIDENCE"
        elif any(o["brand_status"] == "BRAND_CONFLICT" for o in obs) or len(brands | candidates) > 1:
            brand_status = "BRAND_CONFLICT"
            tags.add("brand_conflict")
        elif candidates:
            brand_status = "BRAND_CANDIDATE"
            tags.add("brand_unconfirmed")
        else:
            brand_status = "NO_BRAND"
            tags.add("brand_not_found")
        if any(o["brand_representation"] == "representation_disagreement" for o in obs):
            tags.add("brand_representation_conflict")
        if any(o["model_status"] == "MODEL_CONFLICT" for o in obs) or len(originals) > 1:
            model_status = "MODEL_CONFLICT"
            tags.add("model_conflict")
        elif "model" in item:
            model_status = "MODEL_CONFIRMED"
        elif brand_status in {"NO_BRAND","BRAND_CONFLICT"}:
            model_status = "MODEL_BLOCKED_BY_BRAND"
        elif len(model_candidates) > 1:
            model_status = "MODEL_CANDIDATE_AMBIGUOUS"
            tags.add("model_candidate_ambiguous")
        elif model_candidates:
            model_status = "MODEL_CANDIDATE"
            tags.add("model_unconfirmed")
        else:
            model_status = "MODEL_UNRESOLVED"
            tags.add("model_not_found")
        item["identity"] = {"brand_status": brand_status, "model_status": model_status,
            "brand_candidates": sorted(candidates), "brand_candidate_alternatives": sorted(alternatives),
            "model_candidates": sorted(model_candidates),
            "offers": obs}
        if adaptive_cascade:
            adaptive = [o["adaptive_identity_review"] for o in obs]
            brands = {o["brand_candidate"] for o in adaptive if o["brand_candidate"]}
            models = {o["model_candidate"] for o in adaptive if o["model_candidate"]}
            item["identity"]["adaptive_brand_candidate"] = next(iter(brands)) if len(brands)==1 else None
            item["identity"]["adaptive_model_candidate"] = next(iter(models)) if len(brands)==len(models)==1 else None
            item["identity"]["adaptive_brand_status"] = "candidate" if len(brands)==1 else "ambiguous" if brands else "unresolved"
            counters["adaptive_canonical_brand_candidates"] += len(brands)==1
            reference = review_model_reference([adapted[i] for i in item["members"]], obs)
            if reference is not None:
                item["identity"]["adaptive_model_reference_review"] = reference
                counters["adaptive_model_reference_" + reference["status"]] += 1
        item["identity_review_tags"] = sorted(tags)
        counters["canonical_"+brand_status] += 1
        counters["canonical_"+model_status] += 1
        counters["identity_review_products"] += bool(tags)
    return public, dict(sorted(counters.items()))


def combine_review_tags(public):
    """Preserve specification/matching review tags; distinguish identity status."""
    for item in public["products"]:
        tags = set(item.get("review_tags", ())) | set(item.get("identity_review_tags", ()))
        item["review_tags"] = sorted(tags)
        item["review_required"] = bool(tags)
    return public
