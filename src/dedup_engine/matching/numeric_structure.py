"""Positive typed structural evidence, never a standalone merge authority."""
from collections import Counter
import math
from dedup_engine.learning.component_mapping import compare
from dedup_engine.learning.numeric_structure import supported_order, explicit_order_ok, explicit_permutation_ok
from dedup_engine.learning.same_field_order import permutation


def build_numeric_postprocessor(snapshot, products, idf_cap):
    events, diagnostics = {}, Counter()
    def scope(p):
        prod = products[p]
        return str(prod["category_id"]), str(prod["store_id"]), p
    def post(a, b, result):
        if result.get("status") != "eligible" or result.get("hard") or result.get("variant_unknown"):
            return result
        family = snapshot.signatures.get(a)
        if not family or snapshot.signatures.get(b) != family:
            diagnostics["family_unresolved"] += 1
            return result
        matched = {f for f, _, _ in result.get("matched", [])}
        matched.update(result.get("description_compatibility_fields", ()))
        added = []
        # Preserve the original soft conflict for canonical review.
        same = getattr(snapshot, "same_field", None)
        if same is not None:
            ca,sa,_ = scope(a); cb,sb,_ = scope(b)
            first,second = (a,b) if sa < sb else (b,a)
            ss,ts = sorted((sa,sb))
            if ca == cb and sa != sb:
                soft_counts = Counter(f for f,*_ in result.get("soft", ()))
                for f,n in soft_counts.items():
                    if n != 1 or f in matched:
                        continue
                    x = same.observations.get((first,f))
                    y = same.observations.get((second,f))
                    if not x or not y:
                        continue
                    ra,da,va,fa = x
                    rb,db,vb,fb = y
                    order = permutation(va,vb) if da == db else None
                    if order is None or order == tuple(range(len(va))):
                        continue
                    key = (ca,ss,ts,f,da,len(va))
                    explicit = explicit_permutation_ok(ra,rb,order)
                    if explicit is False or (explicit is None and not supported_order(
                            same.rules.get(key,()), family, (fa,fb), order)):
                        diagnostics["same_field_order_not_supported"] += 1
                        continue
                    count = same.frequency.get((ca,f,da,tuple(sorted(va))),0)
                    if not count:
                        continue
                    points = min(idf_cap,math.log(snapshot.populations[ca]/count))
                    if points <= 0:
                        continue
                    added.append(points)
                    matched.add(f)
                    events[(min(a,b),max(a,b),f)] = {
                        "pair": (a,b), "kind": "same_field_permutation",
                        "filter": f, "points": points, "order": order}
                    diagnostics["same_field_accepted"] += 1
        for key, rel in snapshot.relations.items():
            cat, store, field, domain, arity = rel.source
            for source, target in ((a, b), (b, a)):
                if (scope(source)[:2], scope(target)[:2]) != ((cat, store), (cat, rel.target_store)):
                    continue
                cf = snapshot.field_map.get((source, field))
                gs = tuple(snapshot.field_map.get((target, f)) for f in rel.fields)
                if cf is None or None in gs or len(set(gs)) != arity or cf in gs:
                    diagnostics["field_mapping"] += 1
                    continue
                if cf in matched or set(gs) & matched:
                    diagnostics["already_scored"] += 1
                    continue
                sr, tr = snapshot.offers.get(scope(source), {}), snapshot.offers.get(scope(target), {})
                entry = sr.get(field)
                if not entry or entry[0] != domain or len(entry[1]) != arity:
                    diagnostics["missing_compound"] += 1
                    continue
                if any(z[0] == domain and len(z[1]) == arity for z in tr.values()):
                    diagnostics["alternative_compound"] += 1
                    continue
                soft = {f for f,*_ in result.get("soft", ())}
                if cf in soft or set(gs) & soft:
                    diagnostics["conflicting_fields"] += 1
                    continue
                scalars = {f: z[1][0] for f, z in tr.items() if z[0] == domain and len(z[1]) == 1}
                status, order = compare(entry[1], scalars, rel.fields)
                if status != "unique_exact":
                    diagnostics[status] += 1
                    continue
                form = (snapshot.formats.get((source, field)),
                        tuple(snapshot.formats.get((target, f)) for f in rel.fields))
                if form[0] is None or any(x is None for x in form[1]):
                    diagnostics["missing_format"] += 1
                    continue
                axis = explicit_order_ok(field, order)
                if axis is False or (axis is None and not supported_order(snapshot.rules.get(key, ()), family, form, order)):
                    diagnostics["order_not_supported"] += 1
                    continue
                signature = tuple(sorted(entry[1]))
                points = min(idf_cap, math.log(snapshot.populations[cat] /
                                  max(1, snapshot.frequency.get((key, signature), 1))))
                if points <= 0:
                    continue
                # Keep typed evidence outside matched attributes: canonical review
                # must not interpret base-unit fractions as raw catalog values.
                added.append(points)
                matched.add(cf); matched.update(gs)
                events[(min(a, b), max(a, b), cf)] = {
                    "pair": (a, b), "kind": "compound_to_scalar_exact",
                    "filter": cf, "fields": gs, "points": points,
                    "source": source, "target": target}
                diagnostics["accepted"] += 1
        if not added:
            return result
        positive = result["positive"] + sum(added)
        penalty = result["penalty"]
        return dict(result, positive=positive, score=positive - penalty,
                    ratio=positive / (positive + penalty),
                    numeric_structure_points=sum(added))
    return post, events, diagnostics
