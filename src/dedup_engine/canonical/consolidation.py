"""Validate groups and build canonical records from reciprocal candidate pairs."""
from collections import defaultdict, Counter
from itertools import combinations


def consolidate(mutual_pairs, ambiguous, stats, stores, effective, BOOL_TRUE, compare, N, products, tokens, attrs, new_attr, get_values, multi_filters, concrete, internal_conflicts, *, review=None):
    graph = defaultdict(set)
    for a, b in mutual_pairs:
        graph[a].add(b)
        graph[b].add(a)

    def components(nodes):
        remaining = set(nodes)
        while remaining:
            root = min(remaining)
            remaining.remove(root)
            found = {root}
            stack = [root]
            while stack:
                node = stack.pop()
                new = graph[node] & remaining
                remaining.difference_update(new)
                found.update(new)
                stack.extend(new)
            yield found

    def valid_group(group):
        group_stores = [stores[pid] for pid in group]
        if len(group_stores) != len(set(group_stores)):
            return False
        present_union = defaultdict(set)
        absent_union = defaultdict(set)
        for pid in group:
            for f, (present, absent) in effective[pid].items():
                present_union[f].update(present)
                absent_union[f].update(absent)
        for f in present_union.keys() | absent_union.keys():
            present = present_union[f]
            absent = absent_union[f]
            if present & absent or (BOOL_TRUE in absent and present):
                return False
        for a, b in combinations(sorted(group), 2):
            if compare(a, b)['status'] != 'eligible':
                return False
        return True
    approved = []
    for group in components(graph.keys()):
        if len(group) < 2:
            continue
        if valid_group(group):
            approved.append(group)
            continue
        stats['global_conflicts'] += 1
        bridges = set()
        for pid in group:
            neighbor_stores = Counter((stores[other] for other in graph[pid] & group))
            if any((n > 1 for n in neighbor_stores.values())):
                bridges.add(pid)
            for a, b in combinations(sorted(graph[pid] & group), 2):
                if compare(a, b)['status'] != 'eligible':
                    bridges.add(pid)
        stats['bridge_nodes'] += len(bridges)
        ambiguous.update(bridges)
        for subgroup in components(group - bridges):
            if len(subgroup) >= 2 and valid_group(subgroup):
                approved.append(subgroup)
            else:
                ambiguous.update(subgroup)
    # Resolve only disjoint proposals before materializing any product.
    if review is not None:
        approved.extend(review(approved, valid_group))
    merged_members = set()
    for group in approved:
        assert not merged_members & group
        assert valid_group(group)
        merged_members.update(group)
    all_groups = approved + [{pid} for pid in range(N) if pid not in merged_members]
    canonicals = []
    for group in sorted(all_groups, key=min):
        raw_titles = sorted({str(products[pid].get('title') or '') for pid in group})
        valid_titles = [title for title in raw_titles if len(tokens(title)) >= 2]
        display_title = min(valid_titles or raw_titles, key=lambda x: (len(x), x))
        merged_attrs = {}
        for pid in sorted(group):
            for f, attr in attrs[pid].items():
                target = merged_attrs.setdefault(f, new_attr())
                for direction in ('present', 'absent'):
                    for value, evidence in attr[direction].items():
                        target[direction][value].extend(evidence)
        pending = {}
        for f, attr in merged_attrs.items():
            present, absent = get_values(attr)
            if f not in multi_filters and len(concrete(present)) > 1:
                pending[f] = sorted(concrete(present))
        canonicals.append({'canonical_id': min(group), 'members': sorted(group), 'display_title': display_title, 'search_titles': raw_titles, 'store_ids': sorted({stores[pid] for pid in group}), 'attributes': merged_attrs, 'review_pending': pending, 'status': 'merged' if len(group) > 1 else 'ambiguous' if min(group) in ambiguous else 'conflict' if min(group) in internal_conflicts else 'single'})
    assert sorted((pid for canonical in canonicals for pid in canonical['members'])) == list(range(N))
    stats['merged_groups'] = len(approved)
    stats['merged_products'] = len(merged_members)
    stats['absorbed_products'] = N - len(canonicals)
    stats['canonical_products'] = len(canonicals)
    stats['ambiguous_products'] = len(ambiguous - merged_members)
    return approved, canonicals, merged_members
