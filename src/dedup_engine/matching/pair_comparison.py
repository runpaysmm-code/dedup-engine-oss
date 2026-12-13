"""Pair comparison with explicit stage dependencies; historical scoring unchanged."""

def compare_pair(a, b, stores, categories, internal_conflicts, effective, variant_check, aliases, value_variant_learning, idf, IDF_SINGLE_CAP, brand_filters, BOOL_TRUE, uncertain_filters, concrete, multi_filters, IDF_MULTI_CAP, title_support, value_type, dynamic_signature, identifier_key, annotation_base, v3_normalize_soft_conflicts, MIN_MATCHED_FILTERS, thresholds, MIN_MATCH_RATIO, v8_post_compare):
    result = {'positive': 0.0, 'penalty': 0.0, 'score': 0.0, 'ratio': 0.0, 'matched': [], 'soft': [], 'hard': [], 'status': 'rejected'}
    if stores[a] == stores[b]:
        result['status'] = 'same_store'
        return v8_post_compare(a, b, result)
    if categories[a] != categories[b]:
        result['status'] = 'different_category'
        return v8_post_compare(a, b, result)
    if a in internal_conflicts or b in internal_conflicts:
        result['status'] = 'internal_conflict'
        return v8_post_compare(a, b, result)
    common_filters = effective[a].keys() & effective[b].keys()
    concrete_matches = 0
    variant_matches, variant_conflicts, variant_unknown, variant_checked = variant_check(a, b)
    remaining_variant_conflicts = []
    for conflict in variant_conflicts:
        f, x, y, reason = conflict
        if reason in {'numeric_variant_conflict', 'identifier_variant_conflict'} and isinstance(x, str) and isinstance(y, str):
            cx = aliases.get((f, x), x)
            cy = aliases.get((f, y), y)
            key = (f, *sorted((x, y)))
            if cx == cy and key in value_variant_learning['allowed_pairs']:
                points = min(idf.get((f, cx), 0.0), IDF_SINGLE_CAP)
                variant_matches.append((f, [cx], points))
                continue
        remaining_variant_conflicts.append(conflict)
    result['hard'].extend(remaining_variant_conflicts)
    result['variant_unknown'] = variant_unknown
    scored_values = set()
    for f, values, points in variant_matches:
        if f in brand_filters:
            continue
        evidence_key = tuple(sorted(set(values)))
        if evidence_key in scored_values:
            continue
        scored_values.add(evidence_key)
        if points <= 0:
            continue
        result['positive'] += points
        result['matched'].append((f, values, points))
        concrete_matches += 1
    for f in sorted(common_filters):
        pa, na = effective[a][f]
        pb, nb = effective[b][f]
        if pa & nb or pb & na or (BOOL_TRUE in na and pb) or (BOOL_TRUE in nb and pa):
            result['hard'].append((f, sorted(pa), sorted(pb), 'explicit_polarity'))
            continue
        if f in variant_checked:
            continue
        if f in uncertain_filters[a] or f in uncertain_filters[b]:
            continue
        ca = concrete(pa)
        cb = concrete(pb)
        shared = pa & pb
        if shared and f not in brand_filters:
            cap = IDF_MULTI_CAP if f in multi_filters else IDF_SINGLE_CAP
            points = min(sum((idf.get((f, value), 0.0) for value in shared)), cap)
            result['positive'] += points
            if points > 0:
                result['matched'].append((f, sorted(shared), points))
                if shared - {BOOL_TRUE}:
                    concrete_matches += 1
        if f in multi_filters:
            continue
        if not ca or not cb or ca == cb:
            continue
        va = next(iter(ca))
        vb = next(iter(cb))
        support_a = bool(ca & title_support[a].get(f, set()))
        support_b = bool(cb & title_support[b].get(f, set()))
        type_a = value_type(va)
        type_b = value_type(vb)
        comparable_measurements = type_a == type_b and type_a.startswith('unit:')
        identifier_variant = type_a == 'identifier' and type_b == 'identifier' and (dynamic_signature(va) == dynamic_signature(vb)) and (identifier_key(va) != identifier_key(vb))
        if support_a and support_b or ((support_a or support_b) and (comparable_measurements or identifier_variant)):
            result['hard'].append((f, va, vb, 'title_supported_conflict'))
            continue
        same_base = annotation_base(va) == annotation_base(vb)
        rarity = min(IDF_SINGLE_CAP, max(idf.get((f, va), 0), idf.get((f, vb), 0)))
        penalty = 0.25 if same_base else 0.75 + 0.5 * rarity
        result['penalty'] += penalty
        result['soft'].append((f, va, vb, penalty))
    positive = result['positive']
    v3_normalize_soft_conflicts(result, a, b)
    penalty = result['penalty']
    result['score'] = positive - penalty
    result['ratio'] = positive / (positive + penalty) if positive + penalty > 0 else 0.0
    if result['hard']:
        result['status'] = 'hard_conflict'
    elif concrete_matches < MIN_MATCHED_FILTERS:
        result['status'] = 'insufficient_matches'
    elif result['score'] < thresholds[categories[a]]:
        result['status'] = 'insufficient_idf'
    elif result['ratio'] < MIN_MATCH_RATIO:
        result['status'] = 'excessive_conflicts'
    elif result['variant_unknown']:
        result['status'] = 'variant_unresolved'
    else:
        result['status'] = 'eligible'
    return v8_post_compare(a, b, result)
