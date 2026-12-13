"""Shadow integration with the existing independent facet projector.

Structural hypotheses never authorize new facets, revive withheld evidence,
or change canonical membership. Only current-job input enters discovery.
"""
from collections import Counter, defaultdict
import re

from dedup_engine.learning.component_evidence import extract
from dedup_engine.learning.component_mapping import discover, index, compare
from dedup_engine.normalization.safe_physical import SafePhysicalEvidence
from dedup_engine.normalization.physical_parser import explicit_units
from dedup_engine.config.global_config import UNIT_MAP
from dedup_engine.normalization.text import text_hygiene
from dedup_engine.catalog.specification_facets import project_specifications


def signature(safe, raw, field):
    if not isinstance(raw, str):
        return None
    parser = safe.parser
    match = re.search(r"\(([^()]+)\)\s*$", text_hygiene(field))
    hint = match.group(1).strip() if match else None
    hint = hint if hint in UNIT_MAP else None
    refs = set(explicit_units(parser, raw))
    if hint:
        refs.add(hint)
    for ref in sorted(refs):
        value = safe.parse(raw, field_name=field, reference=ref, unit_hint=hint)
        if value is None:
            continue
        unit = parser._unit(value.unit)
        domain = tuple(sorted((k, str(v)) for k,v in unit.dimensionality.items()))
        base = parser.ureg.get_base_units(unit)[1]
        converted = tuple(parser._convert(v,unit,base) for v in value.values)
        if domain and all(v is not None for v in converted):
            return domain, converted
    return None


def published_field(specs, category, raw_name, name_members):
    raw_name = text_hygiene(raw_name)
    found = []
    for spec in specs:
        if str(spec["category_id"]) != category:
            continue
        scope = (spec["category_id"],spec["name"])
        aliases = {text_hygiene(n) for n in name_members.get(scope, ())}
        aliases.add(text_hygiene(spec["name"]))
        if raw_name in aliases:
            found.append(spec)
    return found[0] if len(found)==1 else None


def assess(public, products, evidence, relations, name_members):
    """Evaluate corroboration of already published values; no write-back."""
    by_offer = index(evidence)
    safe = SafePhysicalEvidence()
    counts = Counter()
    detail = []
    ids = [i for item in public["products"] for i in item["members"]]
    if sorted(ids)!=list(range(len(products))) or any(type(i) is not int for i in ids):
        raise ValueError("Public catalog is not an exact offer partition")
    for relation in relations.values():
        category, source_store, source_field, domain, arity = relation.source
        target_store = relation.target_store
        for item in public["products"]:
            source_ids = [i for i in item["members"] if str(products[i]["category_id"])==category and str(products[i]["store_id"])==source_store]
            target_ids = [i for i in item["members"] if str(products[i]["category_id"])==category and str(products[i]["store_id"])==target_store]
            if not source_ids:
                continue
            compounds = []
            for i in source_ids:
                entry = by_offer.get((category,source_store,i),{}).get(source_field)
                if entry is not None and entry[0]==domain and len(entry[1])==arity:
                    compounds.append(entry[1])
            if not compounds:
                if target_ids:
                    counts["missing_compound"] += 1
                continue
            counts["groups_with_compound"] += 1
            if not target_ids:
                counts["compound_without_counterpart"] += 1
                continue
            if len(compounds)!=len(source_ids):
                counts["incomplete_group"] += 1
                continue
            targets = []
            for i in target_ids:
                values = {f:v[1][0] for f,v in by_offer.get((category,target_store,i),{}).items() if v[0]==domain and len(v[1])==1}
                targets.append(values)
            checks = [compare(c,t,relation.fields) for c in compounds for t in targets]
            statuses = {s for s,_ in checks}
            if "conflict" in statuses or len({tuple(sorted(c)) for c in compounds})!=1:
                counts["conflict"] += 1
                continue
            if "missing" in statuses:
                counts["incomplete_group"] += 1
                continue
            if "ambiguous_positions" in statuses:
                counts["ambiguous_positions"] += 1
                continue
            if len({tuple(t[f] for f in relation.fields) for t in targets})!=1:
                counts["role_conflict"] += 1
                continue
            counts["exact_corrob_groups"] += 1
            specs = item.get("specifications",[])
            confirmed = 0
            for field in relation.fields:
                spec = published_field(specs,category,field,name_members)
                expected = (domain,(targets[0][field],))
                if spec and len(spec["values"])==1 and signature(safe,spec["values"][0],field)==expected:
                    confirmed+=1
                else:
                    counts["scalar_not_already_corroborated"] += 1
            counts["already_corroborated_scalar_assignments"] += confirmed
            if confirmed==arity:
                counts["all_scalar_facets_already_present"] += 1
            spec = published_field(specs,category,source_field,name_members)
            representation = "compound_not_published"
            if spec:
                values = [signature(safe,v,source_field) for v in spec["values"]]
                if len(values)==1 and values[0] and values[0][0]==domain and sorted(values[0][1])==sorted(compounds[0]):
                    representation = "compound_whole_published"
                elif len(values)==arity and all(v and v[0]==domain and len(v[1])==1 for v in values) and sorted(v[1][0] for v in values)==sorted(compounds[0]):
                    representation = "compound_split_into_scalars"
                else:
                    representation = "compound_representation_unresolved"
            counts[representation] += 1
            detail.append({"canonical_id":item["id"],"corroborated_scalars":confirmed,"arity":arity,"compound_representation":representation})
    return {"counts":dict(counts),"exact_group_details":detail,"public_changes":0}


def project_with_component_evidence(public_catalog, canonical_records, multi_filters,
                                    name_members, products, *, boolean_true):
    """Execute existing projection and assess current-run evidence in shadow mode."""
    public, decisions = project_specifications(
        public_catalog, canonical_records, multi_filters, name_members, products,
        boolean_true=boolean_true,
    )
    evidence, extraction = extract(products)
    relations, _ = discover(evidence)
    diagnostics = assess(public,products,evidence,relations,name_members)
    return public, decisions, {"extraction":extraction,"candidate_relations":len(relations),**diagnostics}
