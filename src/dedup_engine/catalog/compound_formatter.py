"""Display-only formatting of already confirmed compound measurements.

No role inference, value equivalence, unit selection by frequency or matching
changes. Keep original values as facet keys and localize only display labels.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import unicodedata

from dedup_engine.config.global_config import BRAND_SPEC_KEYS, MODEL_SPEC_KEYS
from dedup_engine.normalization.text import text_hygiene
from dedup_engine.normalization.physical_parser import ATOM, SEP
from dedup_engine.normalization.decimal_display import finite_decimal
from dedup_engine.normalization.safe_physical import SafePhysicalEvidence


class CompoundFormatter:
    def __init__(self):
        self.safe = SafePhysicalEvidence()

    def format(self, raw, *, field_name, confirmed=False, reference=None,
               unit_hint=None, locale="ro"):
        """Return raw on uncertainty; reference is explicit caller context."""
        if not confirmed or not isinstance(raw, str) or not isinstance(field_name,str):
            return raw
        if not field_name.strip() or text_hygiene(field_name) in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS:
            return raw
        text=unicodedata.normalize("NFKC",raw).strip()
        if len(text)>4096:
            return raw
        chunks=SEP.split(text)
        parts,seps=chunks[::2],chunks[1::2]
        if not 2<=len(parts)<=64:
            return raw
        atoms=[ATOM.fullmatch(part.strip()) for part in parts]
        if not all(atoms):
            return raw
        units=[a.group("unit") for a in atoms]
        shared=all(s!=";" for s in seps) and units[-1] and all(u is None for u in units[:-1])
        resolved=[u or (units[-1] if shared else unit_hint) for u in units]
        # Identical literal units require no Pint conversion. In particular,
        # pixel counts and other commercial units are not physical lengths.
        if len(set(resolved))==1 and (reference is None or reference==resolved[0]):
            if resolved[0] is None and any(s==";" for s in seps):
                return raw
            if any(u and len(u)==1 and u!='"' and not a.group("gap") and u!=unit_hint
                   for a,u in zip(atoms,units)):
                return raw
            values=tuple(Fraction(a.group("number").replace(",",".")) for a in atoms)
            unit=resolved[0]
        else:
            if not reference:
                return raw
            result=self.safe.parse(raw,field_name=field_name,reference=reference,unit_hint=unit_hint)
            if result is None:
                return raw
            values=result.values
            unit=reference
        numbers=[finite_decimal(v) for v in values]
        if any(n is None for n in numbers):
            return raw
        if locale.lower().replace("_","-").split("-")[0]=="ro":
            numbers=[n.replace(".",",") for n in numbers]
        if unit=='"':
            unit="inch"
        return " × ".join(numbers)+(f" {unit}" if unit else "")


def restored_keys(before,after):
    """Only identify actual restoration changes produced by the approved adapter."""
    def index(catalog):
        out={}
        for product in catalog["products"]:
            for spec in product["specifications"]:
                k=(product["id"],spec["category_id"],spec["name"])
                if k in out:
                    raise ValueError("Duplicate specification scope")
                out[k]=tuple(spec["values"])
        return out
    a,b=index(before),index(after)
    if a.keys()!=b.keys():
        raise ValueError("Unexpected field changes")
    return frozenset((*key,values[0]) for key,values in b.items()
                     if len(values)==1 and len(a[key])>1 and values!=a[key])


def display_labels(catalog, confirmed_keys, *, locale="ro"):
    """Separate display sidecar; never replace raw values or facet IDs.

    Facet labels are formatted only when all owners have confirmed evidence.
    If two distinct raw keys have the same rendered label within a field,
    retain original labels rather than silently suggesting a merged facet.
    """
    formatter=CompoundFormatter()
    assignments=[]
    proposals={}
    counts=Counter()
    seen=set()
    for product in catalog["products"]:
        for spec in product["specifications"]:
            for raw in spec["values"]:
                key=(product["id"],spec["category_id"],spec["name"],raw)
                if key not in confirmed_keys:
                    continue
                seen.add(key)
                label=formatter.format(raw,field_name=spec["name"],confirmed=True,locale=locale)
                if label!=raw:
                    proposals[key]=label
    if seen!=set(confirmed_keys):
        raise ValueError("Unknown confirmed display key")
    for (cid,category,name,raw),label in sorted(proposals.items(),key=lambda x:str(x[0])):
        assignments.append({"canonical_id":cid,"category_id":category,"name":name,"value":raw,"display_value":label})
    facet_candidates=[]
    by_label=defaultdict(set)
    for f in catalog["filters"]["specification"]:
        c,n,v=f["category_id"],f["name"],f["value"]
        owners=f["canonical_ids"]
        labels={proposals.get((cid,c,n,v)) for cid in owners}
        label=next(iter(labels)) if owners and len(labels)==1 and None not in labels else v
        by_label[c,n,label].add(v)
        facet_candidates.append((c,n,v,label))
    facets=[]
    for c,n,v,label in facet_candidates:
        if label==v:
            continue
        if len(by_label[c,n,label])!=1:
            counts["facet_label_collision"]+=1
            continue
        facets.append({"category_id":c,"name":n,"value":v,"display_value":label})
    counts["formatted_assignments"]=len(assignments)
    counts["formatted_facet_labels"]=len(facets)
    return {"assignments":assignments,"facets":facets},dict(counts)
