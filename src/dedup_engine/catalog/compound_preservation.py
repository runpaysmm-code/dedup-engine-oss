"""Experimental post-projection preservation of corroborated compound values.

Never changes matching, learns positional roles, or revives withheld fields.
Ambiguous semicolon lists remain untouched; the original raw data is retained.
"""
from collections import Counter, defaultdict
from copy import deepcopy

from dedup_engine.learning.component_evidence import extract
from dedup_engine.learning.component_mapping import discover
from dedup_engine.catalog.component_facet_integration import assess, published_field
from dedup_engine.normalization.text import text_hygiene
from dedup_engine.storage.specifications import parse_specs


def direct_sequence(item, spec, record, products, relation, name_members):
    category, store, field, _, arity = relation.source
    scope = (spec["category_id"], spec["name"])
    names = {text_hygiene(n) for n in name_members.get(scope, ())}
    names.add(text_hygiene(spec["name"]))
    if field not in names or scope in record.get("review_pending", {}):
        return None
    attr = record["attributes"].get(scope)
    if not attr or attr["absent"] or set(attr["present"]) != set(spec["values"]):
        return None
    if len(spec["values"]) != arity or len(set(spec["values"])) != arity:
        return None
    # Inspect original observations across every member, including aliases.
    originals = set()
    source_ids = set()
    for pid in item["members"]:
        product = products[pid]
        observations = [(text_hygiene(n),v) for n,v in parse_specs(product)
                        if isinstance(n,str) and text_hygiene(n) in names]
        if not observations:
            continue
        if str(product["category_id"])!=category or str(product["store_id"])!=store:
            return None
        if len(observations)!=1 or observations[0][0]!=field:
            return None
        raw = observations[0][1]
        if not isinstance(raw,str) or ";" not in raw:
            return None
        originals.add(raw)
        source_ids.add(pid)
    if len(originals)!=1 or not source_ids:
        return None
    raw=next(iter(originals))
    # Require every published fragment to be directly supported by the same
    # raw sequence, with no inferred/negative/foreign evidence.
    for value, evidence in attr["present"].items():
        if not evidence or {e.get("pid") for e in evidence}!=source_ids:
            return None
        if any(e.get("source")!="list" or e.get("raw")!=raw for e in evidence):
            return None
    return raw


def preserve(public, canonical_records, products, name_members, evidence, relations):
    """Return a separate candidate catalog and aggregate diagnostics."""
    out=deepcopy(public)
    records={r["canonical_id"]:r for r in canonical_records}
    items={p["id"]:p for p in out["products"]}
    if len(records)!=len(canonical_records) or len(items)!=len(out["products"]) or set(records)!=set(items):
        raise ValueError("Canonical IDs differ")
    ids=[i for p in out["products"] for i in p["members"]]
    if any(type(i) is not int for i in ids) or sorted(ids)!=list(range(len(products))):
        raise ValueError("Invalid partition")
    for cid,item in items.items():
        if sorted(item["members"])!=sorted(records[cid]["members"]):
            raise ValueError("Canonical membership differs")
    proposals=defaultdict(list)
    counts=Counter()
    for key, relation in relations.items():
        diag=assess(public,products,evidence,{key:relation},name_members)
        for detail in diag["exact_group_details"]:
            if detail["compound_representation"]!="compound_split_into_scalars":
                continue
            counts["split_candidates"]+=1
            if detail["corroborated_scalars"]!=detail["arity"]:
                counts["incomplete_public_corroboration"]+=1
                continue
            cid=detail["canonical_id"]
            item=items[cid]
            spec=published_field(item["specifications"],relation.source[0],relation.source[2],name_members)
            if spec is None:
                counts["unresolved_scope"]+=1
                continue
            raw=direct_sequence(item,spec,records[cid],products,relation,name_members)
            if raw is None:
                counts["unresolved_provenance"]+=1
                continue
            proposals[cid,spec["category_id"],spec["name"]].append(raw)
    for (cid,category,name),values in sorted(proposals.items(),key=lambda x:str(x[0])):
        if len(values)!=1:
            counts["ambiguous_relation"]+=1
            continue
        spec=next(s for s in items[cid]["specifications"] if s["category_id"]==category and s["name"]==name)
        counts["fragments_replaced"]+=len(spec["values"])
        spec["values"]=[values[0]]
        counts["whole_sequences_restored"]+=1
    if counts["whole_sequences_restored"]:
        facets=defaultdict(set)
        for item in out["products"]:
            for spec in item["specifications"]:
                for value in spec["values"]:
                    facets[spec["category_id"],spec["name"],value].add(item["id"])
        out["filters"]["specification"]=[
            {"category_id":c,"name":n,"value":v,"canonical_ids":sorted(ids)}
            for (c,n,v),ids in sorted(facets.items(),key=lambda x:str(x[0]))
        ]
    return out,dict(counts)


def preserve_current_job(public,canonical_records,products,name_members):
    evidence,_=extract(products)
    relations,_=discover(evidence)
    return preserve(public,canonical_records,products,name_members,evidence,relations)
