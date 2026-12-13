"""Run-local candidate diagnostics, never a public identity or matching guard."""
from collections import defaultdict
from types import MappingProxyType

from dedup_engine.extraction.identity.brand_evidence import slug
from dedup_engine.extraction.identity.previous.adaptive_brand_model import find, tok
from dedup_engine.extraction.identity.v22 import EngineV22


def _usable(row, fields, decision):
    return (row["category"] is not None and row["store"] is not None
            and not fields["brand"][1] and not fields["model"][1]
            and decision["brand_status"] != "BRAND_CONFLICT")


def _legacy_span(row, fields, result):
    """Literal candidate and adjacent original Model; never infer its role."""
    if result["brand_status"] in {"NO_BRAND", "BRAND_CONFLICT"}:
        return None, False, False, None, False
    name = result["brand"] or result["brand_candidate"]
    source = result.get("v1_audit", {}).get("brand_audit", {}).get("result", {}).get("source")
    brand = tok(name or "")
    title, model = tok(row["title"]), tok(fields["model"][0] or "")
    hits = find(title, brand)
    if not brand:
        return None, False, False, None, False
    literal = len(hits) == 1
    if not literal:
        # V2.2's current-job family relation is a nonliteral alternative,
        # not a verified role or an independently anchored fallback.
        if source == "learned_family" and not hits:
            return name, False, False, source, False
        return None, False, False, source, False
    model_hits = find(title, model)
    anchored = bool(model and brand != model and len(model_hits) == 1
                    and hits[0] + len(brand) == model_hits[0])
    return name, anchored, len(find(slug(row), brand)) == 1, source, literal


def candidate_evidence(adapted, decisions):
    """Two passes: collect distinct scoped anchors, then emit diagnostics.

    The returned decisions are copies for review only. Never call _project
    with them. Weak/competing proposals are preserved rather than promoted.
    """
    training = [row for (row, fields), decision in zip(adapted, decisions, strict=True)
                if _usable(row, fields, decision)]
    engine = EngineV22(training) if training else None
    observations = []
    support = defaultdict(set)
    for (row, fields), decision in zip(adapted, decisions, strict=True):
        legacy, anchor, url, source, literal = None, False, False, None, False
        if engine is not None and _usable(row, fields, decision):
            legacy, anchor, url, source, literal = _legacy_span(row, fields, engine.extract(row))
        if anchor:
            support[row["category"], tok(legacy)].add(
                (row["store"], tok(fields["model"][0])))
        observations.append((legacy, anchor, url, source, literal))
    frozen = MappingProxyType({k: frozenset(v) for k, v in support.items()})
    output = []
    for (row, fields), decision, (legacy, anchor, url, source, literal) in zip(
            adapted, decisions, observations, strict=True):
        old = decision["brand_candidate"]
        public = decision["brand"]
        explicit = fields["brand"][0]
        title, u = tok(row["title"]), slug(row)
        explicit_tokens = tok(explicit or "")
        model_tokens = tok(fields["model"][0] or "")
        anchors = frozen.get((row["category"], tok(legacy or "")), frozenset())
        distinct = {m for _, m in anchors}
        other_models = distinct - {model_tokens}
        resolution = "baseline" if old else "none"
        alternatives = set()
        review = dict(decision)
        if decision["brand_status"] == "BRAND_CONFLICT":
            resolution = "blocked_conflict"
        elif public:
            resolution = "public_unchanged"
        elif old and legacy and tok(old) != tok(legacy):
            alternatives.update((old, legacy))
            resolution = "ambiguous"
        elif old and legacy:
            resolution = ("weak_agreement" if source == "learned_prefix_position" and not distinct
                          else "agreement")
        elif not old and legacy and literal and (anchor or len(other_models) >= 2):
            # Recovered proposals are not fed back into public projection.
            review.update(brand_candidate=legacy, brand_status="BRAND_CANDIDATE",
                          brand_reason="model_anchor_fallback" if anchor else "known_anchor_fallback")
            resolution = "recovered"
        elif not old and legacy:
            alternatives.add(legacy)
            resolution = "weak_alternative"
        longer = bool(old and legacy and len(tok(legacy)) > len(tok(old))
                      and tok(legacy)[:len(tok(old))] == tok(old) and anchor and url)
        tags = []
        if resolution == "ambiguous":
            tags.append("brand_candidate_disagreement")
        if resolution == "weak_alternative":
            tags.append("brand_candidate_weak_alternative")
        if resolution == "weak_agreement":
            tags.append("brand_candidate_weak_agreement")
        if longer and resolution == "ambiguous":
            tags.append("brand_candidate_multitoken_alternative")
        if explicit_tokens and not find(title, explicit_tokens) and not find(u, explicit_tokens):
            tags.append("brand_attribute_uncorroborated")
        if explicit_tokens and explicit_tokens == model_tokens:
            tags.append("brand_model_value_overlap")
        output.append((review, {
            "baseline_candidate": old,
            "legacy_candidate": legacy,
            "legacy_source": source,
            "legacy_literal_title": literal,
            "resolution": resolution,
            "selected_candidate": review["brand_candidate"] if resolution not in {"ambiguous", "weak_alternative", "weak_agreement", "blocked_conflict"} else None,
            "alternatives": sorted(alternatives),
            "adjacent_original_model": anchor,
            "url_literal_agreement": url,
            "supporting_distinct_models": len(distinct),
            "supporting_other_models": len(other_models),
            "supporting_stores": len({s for s, _ in anchors}),
            "longer_anchored_alternative": longer and resolution == "ambiguous",
            "review_tags": sorted(tags),
        }))
    return tuple(output)
