"""Guard unresolved nested title prefixes using current-job structural evidence."""
from dedup_engine.extraction.identity.previous.adaptive_brand_model import find

def nested_prefix_risks(adapted, nodes, prefixes, *, tok, slug):
    """Flag unresolved nested title slots; missing URL alone is neutral."""
    risks = set()
    for scope, ps in prefixes.items():
        for p in tuple(ps):
            for head, children in nodes[(*scope, p)].items():
                nested = p + (head,)
                if nested in ps or len(children) < 2 or len(nodes[(*scope, p)]) < 2:
                    continue
                omitted, direct = set(), set()
                for r, conflict in adapted:
                    if (r['category'], r['store']) != scope or conflict:
                        continue
                    t, u = tok(r['title']), slug(r)
                    if t[:len(nested)] != nested or len(t) < len(nested) + 2:
                        continue
                    pair = t[len(nested):len(nested) + 2]
                    if any(c.isalpha() for c in pair[0]) and not find(u, (head,)) and len(find(u, pair)) == 1:
                        omitted.add(pair[0])
                    if len(find(u, (head,) + pair)) == 1:
                        direct.add(pair[0])
                heads = set(nodes[(*scope, nested)])
                peers = set(nodes[(*scope, p)]) - {head}
                aligned = {w for w in heads & peers if nodes[(*scope, nested)][w] & nodes[(*scope, p)][w]}
                cross = set()
                for other, other_prefixes in prefixes.items():
                    if other[0] != scope[0] or other == scope:
                        continue
                    for q in other_prefixes:
                        branches = nodes[(*other, q)]
                        cross.update(w for w in heads & branches.keys() if nodes[(*scope, nested)][w] & branches[w])
                if not direct and (len(omitted) >= 2 or aligned or len(cross) >= 2):
                    risks.add((scope, nested))
    return frozenset(risks)


