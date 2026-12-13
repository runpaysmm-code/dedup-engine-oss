"""Independent global recovery and optional learned parent projection."""
from collections import Counter, defaultdict
from copy import deepcopy
import re

from dedup_engine.extraction.identity.v2 import KEYS, key
from dedup_engine.learning.hierarchical_values import Hierarchy, tokens, safe_text, clean_tail, learn_units
from dedup_engine.learning.family_boundary import refine
from dedup_engine.catalog.global_value_evidence import GlobalRecovery


def fallback_tail(title, model, units):
    """Use a unique diagnostic Model boundary, not a public Model assertion."""
    if not model:
        return None
    ts, ms = tokens(title), tokens(model)
    hits = [i for i in range(len(ts)-len(ms)+1) if ts[i:i+len(ms)] == ms]
    if not ms or len(hits) != 1:
        return None
    suffix = ts[hits[0]+len(ms):]
    pos = 0
    seen_unit = False
    seen_number = False
    while pos < len(suffix):
        token = suffix[pos]
        m = re.fullmatch(r"\d+([^\W\d_]+)?", token)
        if m:
            unit = m[1]
            if unit and unit not in units:
                break
            seen_number = True
            seen_unit |= bool(unit)
            pos += 1
        elif seen_number and token in units:
            seen_unit = True
            pos += 1
        else:
            break
    if not seen_unit or not seen_number or pos == len(suffix):
        return None
    fragment = " ".join(suffix[pos:])
    return fragment if safe_text(fragment) else None


def supported_title_values(h, d, g, fragment, family, resolved, *, diagnostic=None, extended_roles=False):
    """Require full-expression or independently supported lexical roles.

    Do not accept an arbitrary phrase merely because it contains one base
    token. All modifiers must have independent detail-field support. Multiple
    memberships require every token to independently denote a base class.
    """
    def decide(values, reason):
        if diagnostic is not None:
            diagnostic["role_decision"] = reason
        return values

    if not safe_text(fragment):
        return decide((), "unsafe_title_fragment")
    learned = h.learn(d, g, family)
    expression = resolved.get("specific") or fragment
    if not safe_text(expression):
        return decide((), "unsafe_resolved_expression")
    ts = tokens(expression)
    if not ts:
        return decide((), "empty_expression")
    exact = {learned["root"](y) for _, x, y in learned["rows"]
             if x in {fragment, expression}}
    # Same-family whole-expression observations are negative constraints,
    # not training examples for a new positive prediction. They must block
    # a speculative multi-class split even when the family is held out.
    all_rows = h.learn(d,g)["rows"]
    whole = {learned["root"](y) for _,x,y in all_rows if x in {fragment,expression}}
    if len(exact) > 1 or len(whole) > 1:
        return decide((), "conflicting_whole_expression")
    value = resolved.get("global_value")
    base = {t: learned["accepted"][t][0] for t in ts if t in learned["accepted"]}
    if whole:
        # A literal observed detail establishes the expression's role, even
        # in the held-out family; the inferred class must still be supported
        # by independent evidence. Never copy the family label by itself.
        independent_base = set(base.values())
        plausible = {h.semantic(g,t,learned["targets"])[0] for t in ts}-{None}
        if value and whole == {value} and (exact == whole or
                extended_roles and independent_base == plausible == {value}):
            return decide((value,), "observed_expression_independent_class")
        return decide((), "whole_expression_lacks_independent_class")
    # Complete literal general values need independent direct field support,
    # even when no detail expression uses the same spelling.
    literal = " ".join(ts)
    direct_families = {fam for fam,_,y in learned["rows"]
                       if y == literal and learned["root"](y) == literal}
    if extended_roles and tuple(tokens(fragment)) == ts and literal in learned["targets"] and len(direct_families) >= h.min_families:
        return decide((literal,), "independent_literal_global") if not value or value == literal else decide((), "literal_semantic_disagreement")
    # Permit literal category vocabulary only as a complete one-token expression.
    if len(ts) == 1:
        direct = h.semantic(g, ts[0], learned["targets"])[0]
        if direct and (ts[0] in base or ts[0] in learned["token_rank"]):
            return decide((direct,), "single_token_role") if not value or value == direct else decide((), "single_token_disagreement")
        return decide((value,), "learned_single_token") if value and base.get(ts[0]) == value else decide((), "single_token_role_unconfirmed")
    classes = set(base.values())
    if len(classes) > 1:
        return decide(tuple(sorted(classes)), "all_tokens_independently_supported") if all(t in base for t in ts) else decide((), "mixed_classes_with_unknown_modifier")
    if not value or classes != {value}:
        return decide((), "base_class_unresolved")
    # A non-base token is permitted only when seen with the same base class
    # in multiple independent original detail observations.
    for t in set(ts)-set(base):
        independent = {fam for fam, x, y in learned["rows"]
                       if t in tokens(x) and learned["root"](y) == value}
        other = {fam for fam, x, y in learned["rows"]
                 if t in tokens(x) and learned["root"](y) != value}
        if len(independent) < h.min_families or other:
            # A neutral descriptive token can legitimately occur with several
            # base classes. It must never behave like an independent class,
            # and every direct observation must have a corroborated base.
            occurrences = [(fam,x,learned["root"](y)) for fam,x,y in learned["rows"]
                           if t in tokens(x)]
            neutral = (extended_roles and not learned["token_rank"].get(t,(None,))[0]
                       and len({fam for fam,_,_ in occurrences}) >= h.min_families
                       and len({x for _,x,_ in occurrences}) >= 2
                       and len({y for _,_,y in occurrences}) >= 2
                       and all({learned["accepted"][w][0] for w in tokens(x)
                                if w in learned["accepted"]} == {y}
                               and {h.semantic(g,w,learned["targets"])[0]
                                    for w in tokens(x)}-{None} == {y}
                               for _,x,y in occurrences))
            if not neutral:
                return decide((), "modifier_role_unconfirmed")
    return decide((value,), "supported_descriptive_roles")


def project_global_values(public, canonical, products, state, categories, stores,
                          rank, *, threshold=.84, margin=.04, include_unresolved=False, extended_roles=False, exact_family_values=False, qualified_roles=False, corroborated_roles=False, variant_events=(), url_alias_roles=False, general_projection=False):
    raw, original = state["raw"], state["signatures"]
    relations = frozenset((d,g) for d,g in state["relations"] if d[0] == g[0]
                          and key(d[1]) not in KEYS["brand"] | KEYS["model"]
                          and key(g[1]) not in KEYS["brand"] | KEYS["model"])
    refined = refine(products, original, categories, state["vocabulary"], raw, canonical)["signatures"]
    # Existing historical model tails are read-only current-job evidence.
    tails = state["original"].get("tails", {})
    h = Hierarchy(raw, refined, relations, rank, threshold=threshold, margin=margin)
    recovery = GlobalRecovery(h, raw, stores, canonical, threshold=threshold, margin=margin)
    units = learn_units(raw)
    exact = None
    if exact_family_values or corroborated_roles or url_alias_roles:
        from dedup_engine.learning.exact_family_values import ExactFamilyValues
        exact = ExactFamilyValues(raw, refined, relations, categories, stores, canonical)
    if qualified_roles:
        from dedup_engine.learning.qualified_value_roles import qualified_value, WithheldExpression
    variant_facets = None
    if corroborated_roles:
        from dedup_engine.learning.variant_facet_evidence import VariantFacetEvidence
        variant_facets = VariantFacetEvidence(variant_events,raw,categories,stores,relations)
    url_aliases = None
    if url_alias_roles:
        from dedup_engine.learning.url_value_aliases import URLValueAliases
        url_aliases = URLValueAliases(products,raw,refined,relations,categories,stores,canonical,exact)
    out = deepcopy(public)
    records = {c["canonical_id"]: c for c in canonical}
    if set(records) != {p["id"] for p in out["products"]}:
        raise ValueError("Canonical IDs differ")
    allowed = defaultdict(set)
    for spec in public["filters"]["specification"]:
        allowed[spec["category_id"],spec["name"]].add(spec["value"])
    counts, review = Counter(), []
    by_general = defaultdict(list)
    for d,g in sorted(relations):
        by_general[g].append(d)
    # Explicit detail/global leave-family-out audit: expected merchant
    # observations are used only after the inference call, never for learning.
    holdout = Counter()
    for d,g in sorted(relations):
        for p,attrs in sorted(raw.items()):
            sig = refined.get(p,{})
            if (not sig.get("known") or not sig.get("anchor")
                    or sig.get("boundary_provisional") or categories[p] != g[0]):
                continue
            dv,gv = attrs.get(d,set()),attrs.get(g,set())
            if len(dv)!=1 or len(gv)!=1 or not safe_text(next(iter(dv))):
                continue
            family=tuple(sig["anchor"])
            text=next(iter(dv))
            prediction=h.resolve(d,g,text,family).get("global_value")
            if not prediction:
                prediction=recovery.semantic(d,g,text,family)["value"]
            expected=h.learn(d,g,family)["root"](next(iter(gv)))
            holdout["abstain" if not prediction else "agree" if prediction==expected else "disagree"]+=1
            if qualified_roles:
                decision={}
                resolved=h.resolve(d,g,text,family)
                withheld=WithheldExpression(h,d,g,family,text)
                old=supported_title_values(withheld,d,g,text,family,resolved,diagnostic=decision)
                if not old and decision.get("role_decision")=="modifier_role_unconfirmed":
                    proposed=qualified_value(withheld,d,g,text,family,resolved)
                    counts["qualified_holdout_"+("abstain" if not proposed else "agree" if proposed==expected else "disagree")]+=1
    counts.update({"holdout_"+k: v for k,v in holdout.items()})
    for item in out["products"]:
        ids = tuple(item["members"])
        rec = records[item["id"]]
        if sorted(ids) != sorted(rec["members"]):
            raise ValueError("Canonical membership differs")
        identity = {o["offer_id"]: o for o in item.get("identity",{}).get("offers",())}
        existing = {(s["category_id"],s["name"]): s for s in item["specifications"]}
        for g,details in sorted(by_general.items()):
            if any(categories[p] != g[0] for p in ids):
                continue
            if g in existing:
                counts["existing_preserved"] += 1
                continue
            attr = rec["attributes"].get(g, {})
            if (any(raw.get(p,{}).get(g) for p in ids)
                    or g in rec.get("review_pending",{})
                    or attr.get("absent")):
                counts["explicit_or_conflicting_withheld"] += 1
                if include_unresolved:
                    review.append({"canonical_id":item["id"],"field":g,
                                   "status":"explicit_or_conflicting_withheld","offer_evidence":[]})
                continue
            observations, traces = [], []
            blocked = False
            for d in details:
                for p in ids:
                    detail = raw.get(p,{}).get(d,set())
                    sig = refined.get(p,{})
                    fam = tuple(sig.get("anchor") or ())
                    excluded = tuple(original.get(p,{}).get("anchor") or ()) if sig.get("boundary_provisional") else fam
                    values, method, fragment = (), "no_evidence", None
                    inference = {}
                    if len(detail) == 1:
                        fragment = next(iter(detail))
                        if not safe_text(fragment):
                            method = "unsafe_explicit_detail"
                            blocked = True
                        elif excluded:
                            resolved = h.resolve(d,g,fragment,excluded)
                            inference["resolution_status"] = resolved["status"]
                            inference["global_candidate"] = resolved.get("global_value")
                            if resolved.get("global_value"):
                                values, method = (resolved["global_value"],), resolved["status"]
                            else:
                                proposal = recovery.semantic(d,g,fragment,excluded)
                                method = proposal["method"]
                                if proposal["value"]:
                                    values = (proposal["value"],)
                            # Full original observations can veto an inconsistent
                            # prediction; they cannot create a positive mapping.
                            if values:
                                learned = h.learn(d,g,excluded)
                                whole = {learned["root"](y) for _,x,y in h.learn(d,g)["rows"]
                                         if x in {fragment,resolved.get("specific")}}
                                if whole and whole != set(values):
                                    values, method, blocked = (), "contradictory_detail_class", True
                        else:
                            method = "no_family_boundary"
                    elif len(detail) > 1:
                        method, blocked = "ambiguous_detail", True
                    else:
                        tail = tails.get(p,{})
                        fragment = clean_tail(tail.get("fragment",""),products[p]["title"],units) if tail and excluded else None
                        if not fragment:
                            obs = identity.get(p,{})
                            if obs.get("model_status") == "MODEL_CANDIDATE" and obs.get("brand_status") != "BRAND_CONFLICT":
                                model = obs.get("model_candidate")
                                fragment = fallback_tail(products[p]["title"],model,units)
                                excluded = excluded or tokens(model or "")
                        if fragment and excluded and safe_text(fragment):
                            resolved = h.resolve(d,g,fragment,excluded)
                            inference["resolution_status"] = resolved["status"]
                            inference["global_candidate"] = resolved.get("global_value")
                            values = supported_title_values(h,d,g,fragment,excluded,resolved,diagnostic=inference,extended_roles=extended_roles)
                            method = "title_role_supported" if values else "title_role_abstain"
                            if qualified_roles and not values and inference.get("role_decision")=="modifier_role_unconfirmed":
                                literal = qualified_value(h,d,g,fragment,excluded,resolved)
                                if literal:
                                    values, method = (literal,), "qualified_prefix_role"
                                    inference["role_decision"] = method
                            if exact_family_values and exact is not None and not values and not sig.get("boundary_provisional") and sig.get("known"):
                                literal = exact.propose(p,d,g,fragment,fam,stores[p])
                                if literal and resolved.get("global_value") in (None,literal):
                                    values, method = (literal,), "exact_family_whole_value"
                                    inference["role_decision"] = method
                            if corroborated_roles and not values and sig.get("known") and not sig.get("boundary_provisional"):
                                literal = exact.propose_corroborated(p,d,g,fragment,fam,stores[p],h)
                                if literal and resolved.get("global_value") in (None,literal):
                                    values,method=(literal,),"exact_detail_independent_class"
                                    inference["role_decision"]=method
                            if url_aliases is not None and not values and resolved.get("status") in (
                                    "insufficient_evidence","insufficient_detail_support","learned_token","observed_detail"):
                                alias = url_aliases.propose_details(p,d,g,fragment,fam)
                                if alias and resolved.get("global_value") in (None,alias["value"]):
                                    values,method=(alias["value"],),"url_alias_role"
                                    inference["role_decision"]=method
                                    inference["url_alias_evidence"]=alias
                        elif fragment:
                            method = "unsafe_or_unanchored_title_tail"
                        else:
                            method = "no_supported_title_boundary"
                    if corroborated_roles and not values and not detail and not blocked:
                        literal=variant_facets.propose(p,d,g,fragment)
                        if literal and inference.get("global_candidate") in (None,literal):
                            values,method=(literal,),"validated_variant_field"
                            inference["role_decision"]=method
                    if values:
                        observations.append((p,tuple(sorted(set(values))),method))
                    counts["offer_"+method] += 1
                    traces.append({"offer_id":p,"detail_field":d,"fragment":fragment,
                                   "method":method,"values":list(values),**inference})
            choices = {v for _,v,_ in observations}
            status = None
            if blocked or len(choices)>1:
                status = "conflict_review"
            elif not choices:
                status = "unresolved"
            else:
                values = next(iter(choices))
                if not set(values) <= allowed[g]:
                    status = "unpublished_vocabulary"
                elif set(attr.get("present",{})) - set(values):
                    status = "derived_conflict"
            if status:
                counts[status] += 1
                if include_unresolved or general_projection:
                    review.append({"canonical_id":item["id"],"field":g,"status":status,
                                   "offer_evidence":traces})
                continue
            item["specifications"].append({"category_id":g[0],"name":g[1],"values":list(values)})
            counts["new_fields"] += 1
            counts["new_memberships"] += len(values)
            review.append({"canonical_id":item["id"],"field":g,"values":values,
                           "offer_evidence":[{"offer_id":p,"method":m,**(
                               {"url_alias_evidence":[t["url_alias_evidence"] for t in traces
                                if t["offer_id"]==p and t["method"]==m]} if m=="url_alias_role" else {})}
                               for p,_,m in observations]})
        item["specifications"].sort(key=lambda s:str((s["category_id"],s["name"])))
    if general_projection:
        from dedup_engine.catalog.general_projection import project_general
        mapping = project_general(out["products"], h, review, records, allowed, counts)
        if not include_unresolved:
            review = [entry for entry in review if "values" in entry]
    else:
        mapping = {}
    rebuild_index(out, public["filters"]["specification"], mapping)
    return out, dict(counts), review


def rebuild_index(out, previous=(), mapping=None):
    """Check old memberships against the same index used to publish the new ones."""
    mapping = mapping or {}
    facets = defaultdict(set)
    for item in out["products"]:
        for spec in item["specifications"]:
            for v in spec["values"]:
                facets[spec["category_id"],spec["name"],v].add(item["id"])
    for spec in previous:
        field = spec["category_id"], spec["name"]
        value = mapping.get((field, spec["value"]), spec["value"])
        ids = facets.get((*field, value))
        if ids is None or not ids.issuperset(spec["canonical_ids"]):
            raise RuntimeError("Lost a published specification membership")
    out["filters"]["specification"] = [
        {"category_id":c,"name":n,"value":v,"canonical_ids":sorted(ids)}
        for (c,n,v),ids in sorted(facets.items(),key=lambda x:str(x[0]))]
