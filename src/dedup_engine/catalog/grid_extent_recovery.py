"""Corroborated pixel-grid extent, independent of axis order.

Uses original same-group values, explicit normalized units and the physical
identity pixels_diagonal = density * diagonal_inches. No field-name,
category or product vocabulary. Never infer width/height or change matching.
"""
import re
from collections import defaultdict,Counter
from decimal import Decimal,localcontext
from copy import deepcopy
from dedup_engine.catalog.explicit_facet_recovery import _raw,_sequence,_identity
from dedup_engine.config.global_config import UNIT_MAP
from dedup_engine.extraction.identity.v2 import key
from dedup_engine.learning.numeric_structure import axis_labels

def scalar_interval(name,value,unit):
    if not isinstance(value,str) or len(value)>128:
        return None
    text=key(value).replace(",",".")
    m=re.fullmatch(r"(\d+(?:\.\d+)?)\s*([^\d\s].*)?",text)
    if not m:
        return None
    hint=re.search(r"\(([^()]*)\)\s*$",name)
    h=UNIT_MAP.get(hint[1].strip()) if hint else None
    suffix=m[2]
    u=("inch" if suffix=='"' else UNIT_MAP.get(suffix)) if suffix else h
    if u!=unit or (h is not None and h!=u):
        return None
    v=Decimal(m[1])
    if v<=0:
        return None
    half=Decimal(5).scaleb(v.as_tuple().exponent-1)
    return v,v-half,v+half

def unique_scalar(row,unit):
    """Return (unique observation, ambiguity), never treat ambiguity as absence."""
    found=[]
    for name,values in row.items():
        hint=re.search(r"\(([^()]*)\)\s*$",name)
        hinted=bool(hint and UNIT_MAP.get(hint[1].strip())==unit)
        suffixes=[isinstance(v,str) and bool(re.search(r"(?<!\w)"+re.escape(unit)+r"\s*$",key(v))) for v in values]
        matches=[scalar_interval(name,v,unit) for v in values]
        if not (hinted or any(suffixes) or any(matches)):
            continue
        if len(values)!=1 or not matches[0]:
            return None,True
        found.append((name,matches[0]))
    if len(found)>1:return None,True
    return (found[0] if found else None),False


def geometry(shape,left,right):
    # Both stores must report the same original diagonal, and one store
    # explicitly reports density in its own independent field.
    a,ac=unique_scalar(left,"inch");b,bc=unique_scalar(right,"inch")
    d,dc=unique_scalar(right,"ppi")
    if ac or bc or dc or not a or not b or not d or a[1][0]!=b[1][0]:
        return None
    if len({b[0],d[0]})!=2:
        return None
    lo=max(a[1][1],b[1][1]);hi=min(a[1][2],b[1][2])
    if lo<=0 or hi<lo or d[1][1]<=0:
        return None
    with localcontext() as ctx:
        ctx.prec=40
        square=sum(v*v for v in shape)
        if not (lo*d[1][1])**2<=square<=(hi*d[1][2])**2:
            return None
        # An explicit density in the other store must agree too.
        e,ec=unique_scalar(left,"ppi")
        if ec:return None
        if e and not (lo*e[1][1])**2<=square<=(hi*e[1][2])**2:
            return None
        return {"diagonal_inches":str(a[1][0]),"reported_ppi":str(d[1][0]),
                "calculated_ppi":str((square.sqrt()/a[1][0]).quantize(Decimal(".001"))),
                "raw_diagonal_fields":[a[0],b[0]],"raw_density_field":d[0]}

def witness(rec,f,products,raw,names):
    if _identity(f,names) or len(rec["members"])!=2:
        return None
    attr=rec["attributes"][f]
    if attr["absent"] or f in rec.get("review_pending",{}):
        return None
    members=rec["members"]
    if any(products[i]["category_id"]!=f[0] for i in members):return None
    if None in {products[i]["store_id"] for i in members} or len({products[i]["store_id"] for i in members})!=2:
        return None
    aliases={key(n) for n in names.get(f,())}|{key(f[1])}
    obs=[]
    for i in members:
        entries=[(n,v) for n,values in raw[i].items() if n in aliases for v in values]
        if len(entries)!=1:
            return None
        n,v=entries[0];z=_sequence(v)
        if not z or len(z[0])!=2 or any(x!=x.to_integral_value() for x in z[0]):
            return None
        if any(axis_labels(k) is not None or re.search(r"\s+[x×/]\s+|;|,",k) for k in (n,f[1])):
            return None
        evidence=[(value,e) for value,es in attr["present"].items() for e in es if e.get("pid")==i]
        if not evidence or any(e.get("source") not in {"original","list"} or e.get("raw")!=v for _,e in evidence):
            return None
        values={value for value,e in evidence}
        if z[2]=="list":
            from dedup_engine.normalization.quantity import normalize_quantity
            expected={normalize_quantity(x.strip()) for x in key(v).split(";")}
            if len(expected)!=2 or values!=expected:return None
        elif len(values)!=1 or _sequence(next(iter(values)))!=z:return None
        obs.append((i,n,v,z,values))
    a,b=obs
    if a[3][1] is None:a,b=b,a
    if a[3][1]!="px" or b[3][1] is not None or b[3][2]!="compound":
        return None
    if len(b[4])!=1 or _sequence(next(iter(b[4])))!=b[3]:
        return None
    x,y=a[3][0],b[3][0]
    if x!=y and x!=y[::-1]:
        return None
    proof=geometry(x,raw[a[0]],raw[b[0]])
    if not proof:
        return None
    scope=(f,products[a[0]]["store_id"],a[1],products[b[0]]["store_id"],b[1])
    return {"scope":scope,"shape":tuple(sorted(x)),"order":"same" if x==y else "reversed",
            "label":next(iter(b[4])),"raw":[a[2],b[2]],"offers":[a[0],b[0]],**proof}

def audit(public,canonical,products,multi,names):
    raw=_raw(products);refs=defaultdict(dict);rows=[]
    group={i:r["canonical_id"] for r in canonical for i in r["members"]}
    if sorted(i for r in canonical for i in r["members"])!=list(range(len(products))):
        raise ValueError("Partition differs")
    if {p["id"]:sorted(p["members"]) for p in public["products"]}!={r["canonical_id"]:sorted(r["members"]) for r in canonical}:
        raise ValueError("Public partition differs")
    published={(p["id"],(s["category_id"],s["name"])) for p in public["products"] for s in p["specifications"]}
    labels={(f["category_id"],f["name"],f["value"]) for f in public["filters"]["specification"]}
    for rec in canonical:
        cid=rec["canonical_id"]
        for f in rec["attributes"].keys() & multi:
            w=witness(rec,f,products,raw,names)
            if not w:continue
            refs[w["scope"]][cid]=w["shape"]
            rows.append((cid,f,w))
    # The chosen display label must be a unique unitless label for this
    # observed grid shape in the existing field vocabulary. It must also
    # have a literal raw witness in another canonical group at that store.
    shape_labels=defaultdict(set)
    for c,n,v in labels:
        z=_sequence(v)
        if z and z[1] is None and z[2]=="compound" and len(z[0])==2:
            shape_labels[(c,n),tuple(sorted(z[0]))].add(v)
    raw_labels=defaultdict(set)
    for i,row in enumerate(raw):
        for n,vs in row.items():
            if len(vs)!=1:continue
            z=_sequence(vs[0])
            if z and z[1] is None and z[2]=="compound" and len(z[0])==2:
                raw_labels[products[i]["category_id"],products[i]["store_id"],n,z[0]].add(group[i])
    results=[]
    for cid,f,w in rows:
        if (cid,f) in published or w["order"]!="reversed":
            continue
        others={i:s for i,s in refs[w["scope"]].items() if i!=cid and s!=w["shape"]}
        if len(set(others.values()))<2 or (*f,w["label"]) not in labels:
            continue
        if shape_labels[f,w["shape"]]!={w["label"]}:
            continue
        z=_sequence(w["label"])
        literal_refs=raw_labels[f[0],w["scope"][3],w["scope"][4],z[0]]-{cid}
        if not literal_refs:continue
        results.append({"canonical_id":cid,"field":list(f),"value":w["label"],
             "reference_groups":sorted(others),"literal_label_reference_groups":sorted(literal_refs),"reference_distinct_shapes":len(set(others.values())),
             **{k:v for k,v in w.items() if k not in ("scope","shape","label")}})
    return {"role_witnesses":len(rows),"orders":dict(Counter(w["order"] for _,_,w in rows)),
            "candidate_grid_shapes":sorted(results,key=lambda r:r["canonical_id"]),
            "scope":"Orientation-independent pixel grid size; does not establish width/height axis semantics."}

def recover(public,canonical,products,multi,names):
    """Add only an existing literal grid-size label to a previously empty facet.

    This is an orientation-neutral filter representation, not an assignment
    of axes or a change to the original source observations.
    """
    report=audit(public,canonical,products,multi,names)
    out=deepcopy(public)
    by_id={p["id"]:p for p in out["products"]}
    facets={(f["category_id"],f["name"],f["value"]):f for f in out["filters"]["specification"]}
    for e in report["candidate_grid_shapes"]:
        c,n=e["field"];v=e["value"];cid=e["canonical_id"]
        p=by_id[cid]
        if any((s["category_id"],s["name"])==(c,n) for s in p["specifications"]):
            raise ValueError("Existing field cannot be overwritten")
        p["specifications"].append({"category_id":c,"name":n,"values":[v]})
        p["specifications"].sort(key=lambda s:str((s["category_id"],s["name"])))
        f=facets[c,n,v]
        f["canonical_ids"]=sorted(set(f["canonical_ids"])|{cid})
    return out,report
