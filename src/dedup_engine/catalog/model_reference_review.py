"""Explain canonical Model disagreements without treating suffixes as aliases."""
from collections import defaultdict
import re
from types import MappingProxyType

from dedup_engine.config.global_config import TRUE_VALUES, FALSE_VALUES, UNIT_MAP
from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok, find, TOKEN, norm
from dedup_engine.extraction.identity.v2 import KEYS, key
from dedup_engine.normalization.quantity import normalize_quantity
from dedup_engine.matching.numeric_variant_guard import comparable, quantity_unit


def brand_anchor_counts(adapted, observations):
    """Only explicit, nonconflicting Brand fields establish the Brand role."""
    anchors = defaultdict(set)
    for (row, fields), obs in zip(adapted, observations, strict=True):
        brand, conflict = fields["brand"]
        if brand and not conflict and obs["brand_status"] == "BRAND_CONFIRMED":
            anchors[row["category"]].add(tok(brand))
    return MappingProxyType({k: frozenset(v) for k, v in anchors.items()})


def brand_public_reason(row, observation, anchors):
    if observation["brand"]:
        return "existing_eligible_brand"
    if observation["brand_status"] == "BRAND_CONFLICT":
        return "conflicting_brand_evidence"
    candidate = observation["adaptive_identity_review"]["brand_candidate"]
    if not candidate:
        return "no_brand_candidate"
    names = anchors.get(row["category"], frozenset())
    if not names:
        return "no_explicit_brand_role_anchors_in_category"
    if tok(candidate) not in names:
        return "candidate_has_no_explicit_brand_role_anchor"
    return "candidate_does_not_meet_existing_public_evidence_gate"


def suffix_evidence(row, suffix):
    """Literal attribute corroboration, not proof of model equivalence."""
    positive, negative = set(), set()
    for field, raw in row["attrs"].items():
        f = key(field)
        if f in KEYS["brand"] | KEYS["model"] or not isinstance(raw, str):
            continue
        value = key(raw)
        if tok(raw) == suffix:
            positive.add(f)
        # Boolean field label may have an explanatory parenthesis. Do not
        # treat arbitrary containing words or a false capability as evidence.
        head = tok(field.split("(", 1)[0].strip())
        if head == suffix:
            if value in TRUE_VALUES:
                positive.add(f)
            if value in FALSE_VALUES:
                negative.add(f)
    return positive, negative


def scalar_attributes(row):
    """Unique raw scalar observations with explicit recognized units or field hints."""
    values=defaultdict(set)
    for field,raw in row["attrs"].items():
        f=key(field)
        if f in KEYS["brand"] | KEYS["model"] or not isinstance(raw,str):
            continue
        text=norm(raw).strip()
        if not re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:[^\W\d_]+)?",text):
            continue
        hint=re.search(r"\(([^()]*)\)\s*$",f)
        unit=UNIT_MAP.get(hint[1].strip()) if hint else None
        normalized=normalize_quantity(raw,hint=unit)
        if quantity_unit(normalized):
            values[normalized].add(f)
    return values


def slash_suffix_evidence(row, suffix, original, brand, anchor_rows):
    """Corroborate a literal slash pair in two distinct raw numeric fields.

    The first unit must come from an unambiguous raw observation and the
    second must be explicit in the title. Apply only approved normalization.
    This is review evidence, not an identity alias or merge guard.
    """
    text=norm(row["title"])
    spans=list(TOKEN.finditer(text))
    title=tuple(m.group() for m in spans)
    hits=find(title,brand)
    if len(hits)!=1:
        return None
    start=hits[0]+len(brand)+len(original)
    end=start+len(suffix)
    if end>len(spans) or title[start:end]!=suffix:
        return None
    fragment=text[spans[start].start():spans[end-1].end()]
    m=re.fullmatch(r"(\d+)\s*/\s*(\d+)\s*([^\W\d_]+)",fragment)
    if not m or m[3] not in UNIT_MAP or len(m[3])<2:
        return None
    right=normalize_quantity(m[2]+" "+m[3])
    if not quantity_unit(right):
        return None
    own=scalar_attributes(row)
    left=[v for v,fs in own.items() if len(fs)==1 and v.split(" ",1)[0]==m[1]
          and v!=right and comparable(v,right)]
    if len(left)!=1 or len(own.get(right,()))!=1:
        return None
    left=left[0]
    own_fields=own[left]|own[right]
    if len(own_fields)!=2:
        return None
    refs=[a for a in anchor_rows if a["store"]!=row["store"]]
    if not refs:
        return None
    ref_fields=set()
    for a in refs:
        attrs=scalar_attributes(a)
        if len(attrs.get(left,()))!=1 or len(attrs.get(right,()))!=1:
            return None
        fields=attrs[left]|attrs[right]
        if len(fields)!=2:
            return None
        ref_fields.update(fields)
    return own_fields,ref_fields,(left,right)


def review_model_reference(adapted, observations):
    """Choose an explicit reference for review only, never a public label.

    A longer literal Model span remains a possible real variant even when
    its suffix is present in specifications. Preserve all alternatives.
    """
    decisions = [o["adaptive_identity_review"] for o in observations]
    candidates = {tok(d["model_candidate"]) for d in decisions if d["model_candidate"]}
    brands = {tok(d["brand_candidate"]) for d in decisions if d["brand_candidate"]}
    if len(candidates) < 2:
        return None
    result = {"status": "unresolved", "reference": None, "suffix_reviews": [],
              "public_eligible": False}
    if (len(brands) != 1 or any(not d["brand_candidate"] for d in decisions)
            or any(o["brand_status"] == "BRAND_CONFLICT" or
                   o["model_status"] == "MODEL_CONFLICT" for o in observations)):
        return dict(result, status="identity_conflict")
    originals = {tok(v) for o in observations for v in o["original_model_values"]}
    if len(originals) != 1:
        return dict(result, status="no_unique_original_model")
    original = next(iter(originals))
    brand = next(iter(brands))
    if original not in candidates or not original or original == brand:
        return dict(result, status="original_not_aligned")
    if len({row["category"] for row,_ in adapted}) != 1:
        return dict(result, status="category_conflict")
    if len({row["store"] for row,_ in adapted if row["store"] is not None}) < 2:
        return dict(result, status="no_independent_store")
    for (row, fields), obs, decision in zip(adapted, observations, decisions, strict=True):
        candidate = tok(decision["model_candidate"] or "")
        title = tok(row["title"])
        hits = find(title, brand)
        if (fields["brand"][1] or fields["model"][1] or len(hits) != 1
                or candidate[:len(original)] != original
                or find(title, candidate) != [hits[0]+len(brand)]):
            return dict(result, status="incompatible_model_spans")
    result["reference"] = " ".join(original)
    anchor_rows = [row for (row,fields) in adapted if tok(fields["model"][0] or "") == original]
    all_supported = True
    for (row,fields), obs, decision in zip(adapted, observations, decisions, strict=True):
        suffix = tok(decision["model_candidate"])[len(original):]
        if not suffix:
            continue
        pos, neg = suffix_evidence(row,suffix)
        refs = [(a, suffix_evidence(a,suffix)) for a in anchor_rows if a["store"] != row["store"]]
        ref_fields = {f for _,(p,n) in refs for f in p}
        conflict = bool(neg or any(n for _,(_,n) in refs))
        supported = bool(pos and ref_fields and not conflict)
        method = "literal_attribute"
        quantities = None
        if not supported and not conflict:
            numeric=slash_suffix_evidence(row,suffix,original,brand,anchor_rows)
            if numeric:
                pos,ref_fields,quantities=numeric
                supported=True
                method="normalized_slash_quantities"
        all_supported &= supported
        result["suffix_reviews"].append({"offer_id":row["id"],"suffix":" ".join(suffix),
             "own_fields":sorted(pos),"reference_fields":sorted(ref_fields),
             "contradictory":conflict,"corroborated":supported,
             "method":method if supported else None,"normalized_quantities":quantities})
    result["status"] = "corroborated_attribute_suffix_review" if all_supported else "original_reference_suffix_unresolved"
    return result
