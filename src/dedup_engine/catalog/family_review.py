"""Run-local family profiling and consensus review; no inference feedback."""
from collections import Counter, defaultdict
from dedup_engine.learning.family_validation import collect_profiles, classify_profiles
from dedup_engine.learning.family_boundary import refine
from dedup_engine.canonical.cross_product_consensus import review_profiles


def evaluate_family_review(products, canonical, state, categories, stores):
    """Return operational diagnostics only, never persist the learned snapshot."""
    raw = state["raw"]
    signatures = state["signatures"]
    vocabulary = state["vocabulary"]
    member_ids = [p for c in canonical for p in c["members"]]
    if sorted(member_ids) != list(range(len(products))):
        raise ValueError("Canonical membership is not an exact offer partition")
    before_rows = collect_profiles(raw, signatures, categories, stores)
    before = classify_profiles(before_rows, canonical)
    boundary = refine(products, signatures, categories, vocabulary, raw, canonical)
    refined = boundary["signatures"]
    rows = collect_profiles(raw, refined, categories, stores)
    after = classify_profiles(rows, canonical)
    consensus = review_profiles(rows, after["rows"], canonical, products,
                                refined, categories, vocabulary)
    # Per-product decisions may be persisted as operational output.
    # Do not export family profiles, support tables or learned vocabulary.
    reviews = defaultdict(list)
    for (family, field), row in consensus["rows"].items():
        for event in row["reviews"]:
            reviews[event["group"]].append({"field": field,
                "status": event["status"], "values": event["values"],
                "candidate": event["candidate"], "listing_evidence": event["listing_evidence"]})
    proposals = []
    for event in boundary["accepted"]:
        proposals.append({"offer_ids": event["ids"], "model_candidate": event["proposed"][1],
                          "status": "provisional_family_boundary",
                          "contrasting_fields": len(event["contrasts"])})
    return {
        "summary": {"before": before["counts"], "after": after["counts"],
                    "provisional_boundaries": len(proposals),
                    "provisional_offers": sum(len(x["offer_ids"]) for x in proposals),
                    "held_boundaries": len(boundary["held"]),
                    "consensus": consensus["counts"],
                    "lexical_hints": consensus["lexical_hint_count"],
                    "review_products": len(reviews), "public_changes": 0},
        "boundary_reviews": proposals,
        "canonical_reviews": [{"canonical_id": g, "decisions": decisions}
                              for g, decisions in sorted(reviews.items())],
    }
