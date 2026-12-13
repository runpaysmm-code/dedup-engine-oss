"""Post-matching, provisional publication of guarded family consensus.

The existing consensus learner is reused with accepted groups only. The
target must be an unresolved direct soft tie. Raw observations, matching
and previously published values are never rewritten or fed back.
"""
from collections import defaultdict, Counter
from copy import deepcopy
from itertools import combinations
import re
from urllib.parse import urlsplit, unquote

from dedup_engine.canonical.cross_product_consensus import review_profiles, lexical_tokens, numeric_listing_evidence
from dedup_engine.learning.family_validation import collect_profiles, classify_profiles
from dedup_engine.learning.family_boundary import refine
from dedup_engine.catalog.canonical_review import select_value
from dedup_engine.catalog.explicit_facet_recovery import _raw, _identity
from dedup_engine.extraction.identity.v2 import key, KEYS
from dedup_engine.normalization.quantity import normalize_quantity
from dedup_engine.config.global_config import UNIT_MAP, NEGATIONS, FALSE_VALUES


def direct_scalar(rec,f,products,raw,names,state_raw):
    """One original scalar, same normalized observation in both evidence paths."""
    a=rec["attributes"].get(f)
    if not a or a["absent"]:return None
    aliases={key(n) for n in names.get(f,())}|{key(f[1])}
    result={}
    for i in rec["members"]:
        values=[(n,v) for n,vs in raw[i].items() if n in aliases for v in vs]
        es=[(v,e) for v,ee in a["present"].items() for e in ee if e.get("pid")==i]
        if len(values)!=1 or not es:return None
        n,original=values[0]
        if not isinstance(original,str) or len(original)>256:return None
        normalized=normalize_quantity(original)
        if any(e.get("source")!="original" or e.get("raw")!=original or v!=normalized for v,e in es):
            return None
        if state_raw.get(i,{}).get(f,set())!={normalized}:return None
        result[i]=normalized
    return result


def scalar_kind(v):
    """Only explicit comparable quantities or literal nonidentifier phrases."""
    m=re.fullmatch(r"[0-9]+(?:\.[0-9]+)? ([^\W\d_]+)",v)
    if m and m[1] in UNIT_MAP:return ("quantity",m[1])
    ts=lexical_tokens(v)
    negative={t for x in NEGATIONS|FALSE_VALUES for t in lexical_tokens(x)}
    if re.fullmatch(r"[^\W\d_]+(?: [^\W\d_]+)+",v) and len(ts)>=2 and all(t.isalpha() for t in ts) and not set(ts)&negative:
        return ("text",)
    return None


def listing_support(value, product):
    if numeric_listing_evidence((value,),product):return True
    ts=lexical_tokens(value)
    if not ts:return False
    for text in (product.get("title") or "",unquote(urlsplit(product.get("url_product") or "").path)):
        tokens=lexical_tokens(text)
        if any(tokens[i:i+len(ts)]==ts for i in range(len(tokens)-len(ts)+1)):return True
    return False


def recover(public,canonical,products,state,categories,stores,pair_results,multi,names,boolean_true):
    records={r["canonical_id"]:r for r in canonical}
    if len(records)!=len(canonical) or sorted(i for r in canonical for i in r["members"])!=list(range(len(products))):
        raise ValueError("Invalid canonical partition")
    if {p["id"]:sorted(p["members"]) for p in public["products"]}!={r["canonical_id"]:sorted(r["members"]) for r in canonical}:
        raise ValueError("Public partition differs")
    raw=_raw(products); state_raw=state["raw"]
    sig=refine(products,state["signatures"],categories,state["vocabulary"],state_raw,canonical)["signatures"]
    def family(i):
        s=sig.get(i,{})
        if (s.get("known") and s.get("raw_confirmed") and not s.get("boundary_provisional") and s.get("anchor")
                and s.get("filter") and any(key(n) in KEYS["model"] for n in set(names.get(tuple(s["filter"]),()))|{s["filter"][1]})):
            return categories[i],tuple(s["anchor"])
        return None
    def model_prefix(i):
        fam=family(i)
        if not fam:return None
        title=lexical_tokens(products[i].get("title") or "")
        anchor=tuple(fam[1])
        matches=[j for j in range(len(title)-len(anchor)+1) if title[j:j+len(anchor)]==anchor]
        if len(matches)!=1:return None
        return title[:matches[0]]
    def brands(i):
        return {key(v) for n,vs in raw[i].items() if n in KEYS["brand"] for v in vs if isinstance(v,str)}
    def accepted(r):
        ms=r["members"]
        return (r["status"]=="merged" and len(ms)>=2 and None not in {stores[i] for i in ms}
                and len({stores[i] for i in ms})==len(ms)
                and len({family(i) for i in ms})==1 and family(ms[0]) is not None
                and all(model_prefix(i) is not None for i in ms)
                and len(set().union(*(brands(i) for i in ms)))<=1
                and all(pair_results.get((a,b),{}).get("status")=="eligible" and not pair_results[(a,b)].get("hard")
                        for a,b in combinations(sorted(ms),2)))
    eligible={cid:r for cid,r in records.items() if accepted(r)}
    ids={i for r in eligible.values() for i in r["members"]}
    rows=collect_profiles({i:v for i,v in state_raw.items() if i in ids},
                          {i:s for i,s in sig.items() if i in ids},categories,stores)
    review=review_profiles(rows,classify_profiles(rows,canonical)["rows"],canonical,products,sig,categories,state["vocabulary"])
    groups={min(r["members"]):cid for cid,r in records.items()}
    out=deepcopy(public);items={p["id"]:p for p in out["products"]}
    events=[];rejected=Counter()
    for (fam,f),row in sorted(review["rows"].items()):
        for event in row["reviews"]:
            if not event["candidate"]:continue
            cid=groups[event["group"]];r=eligible[cid];item=items[cid];ms=r["members"]
            winner_tuple=event["candidate"]
            if (len(winner_tuple)!=1 or f in multi or _identity(f,names) or f not in r.get("review_pending",{})
                or any((s["category_id"],s["name"])==f for s in item["specifications"])):
                rejected["not_missing_singular_pending"]+=1;continue
            winner=winner_tuple[0]
            direct=direct_scalar(r,f,products,raw,names,state_raw)
            if not direct or winner not in direct.values():
                rejected["not_direct_scalar"]+=1;continue
            vals=set(direct.values());kind=scalar_kind(winner)
            if len(vals)!=2 or kind is None or any(scalar_kind(v)!=kind for v in vals):
                rejected["incomparable_or_identifier"]+=1;continue
            _,votes,reason=select_value(r["attributes"][f],set(ms),products,f,pair_results,boolean_true)
            conflicts=[c for c in item.get("conflicts",[]) if (c.get("category_id"),c.get("field"))==f]
            if reason!="tie" or len(conflicts)!=1 or conflicts[0].get("selection_reason")!="tie":
                rejected["not_confirmed_soft_tie"]+=1;continue
            originals={e.get("raw") for v,es in r["attributes"][f]["present"].items() if v!=winner for e in es}
            if any(listing_support(v,products[i]) for v in (vals-{winner})|originals for i in ms):
                rejected["contrary_listing"]+=1;continue
            # Other raw family observations are vetoes, never positive votes.
            # Conflicted target is excluded completely. A distinct value in
            # another group may represent a real variant.
            if any(i not in ms and (categories[i],tuple(sig.get(i,{}).get("anchor") or ()))==fam and state_raw.get(i,{}).get(f,set())-{winner}
                   for i in range(len(products))):
                rejected["other_family_value"]+=1;continue
            refs={}
            target_brands=set().union(*(brands(i) for i in ms))
            target_prefixes={stores[i]:model_prefix(i) for i in ms}
            for gid,other in sorted(eligible.items()):
                if gid==cid or family(other["members"][0])!=fam or f in other.get("review_pending",{}):continue
                other_brands=set().union(*(brands(i) for i in other["members"]))
                if target_brands and other_brands and target_brands!=other_brands:continue
                # At least one same-store literal model context must agree.
                if not any(stores[i] in target_prefixes and model_prefix(i)==target_prefixes[stores[i]] for i in other["members"]):continue
                d=direct_scalar(other,f,products,raw,names,state_raw)
                if d and set(d.values())=={winner}:refs[gid]=other
            if len(set().union(target_brands,*(brands(i) for other in refs.values() for i in other["members"])))>1:
                rejected["identity_conflict"]+=1;continue
            if len(refs)<3:
                rejected["insufficient_matched_references"]+=1;continue
            # Each reference group must be a different configuration, proven
            # by another common original field, never by a repeated listing.
            distinct=[]
            for config in sorted(set(r["attributes"]) - {f}):
                if config in multi or _identity(config,names):continue
                values={}
                for gid,other in {**refs,cid:r}.items():
                    if config in other.get("review_pending",{}):continue
                    d=direct_scalar(other,config,products,raw,names,state_raw)
                    if d and len(set(d.values()))==1:values[gid]=next(iter(d.values()))
                if cid not in values:continue
                by_value=defaultdict(list)
                for gid,v in values.items():
                    if gid!=cid and v!=values[cid]:by_value[v].append(gid)
                if len(by_value)>=3:
                    distinct.append((config,[min(gs) for gs in by_value.values()]))
            if not distinct:
                rejected["no_distinct_configurations"]+=1;continue
            config,chosen=distinct[0]
            ref_stores=Counter(stores[i] for gid in chosen for i in refs[gid]["members"])
            if sum(n>=2 for n in ref_stores.values())<2:
                rejected["insufficient_store_corroboration"]+=1;continue
            proof={"canonical_id":cid,"field":list(f),"value":winner,"reference_groups":sorted(chosen),
                   "reference_store_counts":dict(ref_stores),"configuration_field":list(config),"target_store_votes":votes}
            item["specifications"].append({"category_id":f[0],"name":f[1],"values":[winner]})
            item["specifications"].sort(key=lambda s:str((s["category_id"],s["name"])))
            conflict=conflicts[0]
            conflict.update(selected_value=winner,selection_reason="cross_product_consensus",consensus_evidence=proof)
            item["review_tags"]=sorted(set(item["review_tags"])|{"canonical_value_selected","cross_product_consensus_selected"})
            item["review_required"]=True
            events.append(proof)
    if events:
        facets=defaultdict(set)
        for item in out["products"]:
            for spec in item["specifications"]:
                for v in spec["values"]:facets[spec["category_id"],spec["name"],v].add(item["id"])
        out["filters"]["specification"]=[{"category_id":c,"name":n,"value":v,"canonical_ids":sorted(ids)}
            for (c,n,v),ids in sorted(facets.items(),key=lambda x:str(x[0]))]
    return out,{"matched_reference_offers":len(ids),"review_candidates":sum(bool(e["candidate"]) for row in review["rows"].values() for e in row["reviews"]),
                "rejected":dict(rejected),"memberships":len(events),"events":events}
