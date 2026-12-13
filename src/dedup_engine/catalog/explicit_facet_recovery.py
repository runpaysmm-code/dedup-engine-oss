"""Additive post-matching recovery from independently corroborated raw fields.

No category vocabulary, inferred-label training, or matching feedback.
Only missing fields are eligible. Raw polarity and ordered sequence witnesses
are rechecked, rather than trusting a derived value as an original observation.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import re

from dedup_engine.config.global_config import TRUE_VALUES, UNIT_MAP
from dedup_engine.extraction.identity.v2 import KEYS, key
from dedup_engine.storage.specifications import parse_specs
from dedup_engine.normalization.ordered_compound import parse_ordered_compound
from dedup_engine.normalization.quantity import normalize_quantity
from dedup_engine.normalization.text import split_value


def _raw(products):
    rows=[]
    for p in products:
        fields=defaultdict(list)
        for n,v in parse_specs(p):
            if isinstance(n,str):
                fields[key(n)].append(v)
        rows.append(fields)
    return rows


def _identity(f,names):
    return any(
        key(n) in KEYS["brand"]|KEYS["model"] for n in set(names.get(f,()))|{f[1]})


def _direct(attr,pid):
    return {v for v,es in attr["present"].items()
            if any(e.get("pid")==pid and e.get("source") in {"original","list"} for e in es)}


def _literal_direct(attr,pid,v,raw,f,names):
    aliases={key(n) for n in names.get(f,())}|{key(f[1])}
    for e in attr["present"].get(v,()):
        if e.get("pid")!=pid or e.get("source") not in {"original","list"}:
            continue
        original=e.get("raw")
        if not isinstance(original,str):
            continue
        fields=[n for n in aliases if raw[pid].get(n)==[original]]
        if len(fields)!=1:
            continue
        if key(v)==key(original) or (e.get("source")=="list" and key(v) in {key(x) for x in split_value(original)[0]}):
            return True
    return False


def _boolean_raw(raw,pid,v,evidence):
    vals=raw[pid].get(key(v),())
    return (len(vals)==1 and isinstance(vals[0],str) and key(vals[0]) in TRUE_VALUES
            and evidence and all(e.get("pid")==pid and e.get("source")=="boolean_mapping"
                                 and e.get("raw")==vals[0] for e in evidence))


def _sequence(raw_value):
    if not isinstance(raw_value,str) or len(raw_value)>4096:
        return None
    text=key(raw_value).replace("×","x").replace("х","x")
    text=re.sub(r"(?<=\d),(?=\d)",".",text)
    if ";" in text:
        parts=text.split(";")
        if not 2<=len(parts)<=64:return None
        atoms=[re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s+([^\W\d_]+)\s*",v) for v in parts]
        if not all(atoms):return None
        units={UNIT_MAP.get(a[2]) for a in atoms}
        if len(units)!=1 or None in units:return None
        nums=tuple(Decimal(a[1]) for a in atoms)
        return (nums,next(iter(units)),"list") if all(v>0 for v in nums) else None
    z=parse_ordered_compound(text)
    if not z:return None
    nums,u=z
    if u is not None and u not in UNIT_MAP:return None
    return nums,UNIT_MAP.get(u) if u else None,"compound"


def _sequence_witness(rec,f,products,raw,names):
    """Exactly two independently reported original sequences, same order."""
    ms=rec["members"]; attr=rec["attributes"][f]
    if len(ms)!=2 or attr["absent"] or f in rec.get("review_pending",{}):return None
    if None in {products[i]["store_id"] for i in ms} or len({products[i]["store_id"] for i in ms})!=2:return None
    aliases={key(n) for n in names.get(f,())}|{key(f[1])}
    observations=[]
    for i in ms:
        vs=[(n,v) for n,values in raw[i].items() if n in aliases for v in values]
        if len(vs)!=1:return None
        n,v=vs[0];z=_sequence(v)
        if not z:return None
        evidence=[(value,e) for value,es in attr["present"].items() for e in es if e.get("pid")==i]
        if not evidence or any(e.get("source") not in {"original","list"} or e.get("raw")!=v for _,e in evidence):return None
        vals={value for value,e in evidence}
        nums,unit,form=z
        if form=="list":
            expected={normalize_quantity(x.strip()) for x in key(v).split(";")}
            if len(expected)!=len(nums) or vals!=expected:return None
        elif len(vals)!=1:return None
        else:
            normalized=_sequence(next(iter(vals)))
            if normalized!=z:return None
        observations.append((i,n,z,vals))
    a,b=observations
    if a[2][0]!=b[2][0]:return None
    # Require an explicit-unit witness and a literal unitless compound in
    # the other store. Never sort components or convert implied units.
    if a[2][1] is None:a,b=b,a
    if a[2][1] is None or b[2][1] is not None or b[2][2]!="compound":return None
    role=(f,products[a[0]]["store_id"],a[1],a[2][1],a[2][2],
          products[b[0]]["store_id"],b[1],len(a[2][0]))
    return role,a[2][0],next(iter(b[3]))


def recover(public,canonical,products,multi,names):
    raw=_raw(products)
    records={r["canonical_id"]:r for r in canonical}
    if set(records)!={p["id"] for p in public["products"]}:raise ValueError("Canonical IDs differ")
    seen=[]
    for p in public["products"]:
        if sorted(p["members"])!=sorted(records[p["id"]]["members"]):raise ValueError("Partition differs")
        seen.extend(p["members"])
        if len({products[i]["category_id"] for i in p["members"]})!=1:
            raise ValueError("Cross-category group")
        if any(f[0]!=products[p["members"][0]]["category_id"] for f in records[p["id"]]["attributes"]):
            raise ValueError("Cross-category field")
    if sorted(seen)!=list(range(len(products))):raise ValueError("Partition differs")
    # Unique observed direct target for a literal value, not an alias table
    # based on the engine's own derived boolean mapping.
    direct_targets=defaultdict(set)
    for rec in canonical:
        for f,attr in rec["attributes"].items():
            if _identity(f,names):continue
            for i in rec["members"]:
                for v in _direct(attr,i):direct_targets[f[0],key(v)].add(f)
    bool_refs=defaultdict(set);bool_bad=set();seq_refs=defaultdict(dict);seq_units=defaultdict(set)
    for rec in canonical:
        cid=rec["canonical_id"];ms=rec["members"]
        for f,attr in rec["attributes"].items():
            if _identity(f,names):continue
            if f in multi:
                for i in ms:
                    for v in set(attr["present"]) | set(attr["absent"]):
                        if direct_targets[f[0],key(v)]!={f}:continue
                        k=(f,products[i]["store_id"],key(v))
                        own=[e for e in attr["present"].get(v,()) if e.get("pid")==i]
                        negative=[e for e in attr["absent"].get(v,()) if e.get("pid")==i]
                        vals=raw[i].get(key(v),())
                        literal_ref=any(_literal_direct(attr,j,v,raw,f,names)
                                        for j in ms if products[j]["store_id"]!=products[i]["store_id"])
                        if not literal_ref:continue
                        # Explicit opposite polarity or ambiguous duplicate raw
                        # boolean values veto the role. Omission from a list is
                        # not explicit negative evidence.
                        if negative or (vals and (len(vals)!=1 or not isinstance(vals[0],str)
                                                  or key(vals[0]) not in TRUE_VALUES)):
                            bool_bad.add(k)
                            continue
                        if (not attr["absent"] and f not in rec.get("review_pending",{})
                                and _boolean_raw(raw,i,v,own)):
                            bool_refs[k].add(cid)
            if f in multi:
                witness=_sequence_witness(rec,f,products,raw,names)
                if witness:
                    role,shape,v=witness;seq_refs[role][cid]=shape
                    seq_units[role[:3]+role[4:]].add(role[3])
    existing={(s["category_id"],s["name"],s["value"]) for s in public["filters"]["specification"]}
    out=deepcopy(public);events=[];counts=Counter()
    for p in out["products"]:
        cid=p["id"];rec=records[cid];ms=rec["members"]
        present={(s["category_id"],s["name"]) for s in p["specifications"]}
        for f,attr in sorted(rec["attributes"].items(),key=lambda x:str(x[0])):
            if f in present or f not in multi or _identity(f,names) or attr["absent"] or f in rec.get("review_pending",{}):continue
            values=None;proof=None
            if len(ms)==1 and attr["present"]:
                i=ms[0];refs={}
                aliases={key(n) for n in names.get(f,())}|{key(f[1])}
                # A missing canonical value is not permission to override an
                # original observation of the destination field.
                if products[i]["store_id"] is None or aliases & raw[i].keys():
                    continue
                for v,es in attr["present"].items():
                    k=(f,products[i]["store_id"],key(v))
                    if (direct_targets[f[0],key(v)]!={f} or k in bool_bad
                        or not _boolean_raw(raw,i,v,es) or len(bool_refs[k]-{cid})<2
                        or (*f,v) not in existing):break
                    refs[v]=sorted(bool_refs[k]-{cid})
                else:
                    if refs:
                        values=sorted(refs);proof={"method":"corroborated_raw_boolean","reference_groups":refs}
            if values is None:
                w=_sequence_witness(rec,f,products,raw,names)
                if w:
                    role,shape,v=w
                    other={i:s for i,s in seq_refs[role].items() if i!=cid}
                    # Two different observed numerical shapes exclude mere
                    # copies of one variant as role calibration.
                    if len(set(other.values()))>=2 and seq_units[role[:3]+role[4:]]=={role[3]} and (*f,v) in existing:
                        values=[v];proof={"method":"corroborated_ordered_sequence","reference_groups":sorted(other)}
            if values:
                p["specifications"].append({"category_id":f[0],"name":f[1],"values":values})
                counts[proof["method"]]+=1;counts["memberships"]+=len(values)
                events.append({"canonical_id":cid,"field":list(f),"values":values,**proof})
        p["specifications"].sort(key=lambda s:str((s["category_id"],s["name"])))
    facets=defaultdict(set)
    for p in out["products"]:
        for s in p["specifications"]:
            for v in s["values"]:facets[s["category_id"],s["name"],v].add(p["id"])
    out["filters"]["specification"]=[{"category_id":c,"name":n,"value":v,"canonical_ids":sorted(ids)}
        for (c,n,v),ids in sorted(facets.items(),key=lambda x:str(x[0]))]
    return out,dict(counts),events
