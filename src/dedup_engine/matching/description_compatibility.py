"""Pair-scoped description evidence, not a global value alias."""
import re
from dedup_engine.config.global_config import NEGATIONS, FALSE_VALUES

TOKEN = re.compile(r"[^\W_]+(?:[-+][^\W_]+)*\+?", re.UNICODE)


def tokens(value):
    return tuple(TOKEN.findall(str(value).casefold()))


def containment(x, y):
    short, long = sorted((tokens(x), tokens(y)), key=len)
    if len(short) < 2 or len(short) == len(long):
        return False
    it = iter(long)
    return (all(any(part == token for token in it) for part in short)
            and all(short.count(t) == long.count(t) for t in set(short)))


def description_relation(field, x, y, vocabulary, rank, threshold):
    tx, ty = tokens(x), tokens(y)
    if not tx or not ty or x == y:
        return None
    if set(tx + ty) & (NEGATIONS | FALSE_VALUES | {"not"}):
        return None
    if tuple(t for t in tx if re.search(r"\d", t)) != tuple(
            t for t in ty if re.search(r"\d", t)):
        return None
    full_rank = rank(field, x, {y})
    if not full_rank:
        return None
    full = float(full_rank[0][0])
    if containment(x, y) and full >= threshold:
        return {"relation": "contained_description", "full_score": full}
    def parts(seq):
        return {" ".join(seq[i:j]) for i in range(len(seq))
                for j in range(i + 1, len(seq) + 1)}
    candidates = []
    for q in sorted(parts(tx) & parts(ty) & vocabulary):
        if not any(c.isalpha() for c in q):
            continue
        rr = rank(field, q, {x, y})
        if len(rr) == 2 and min(z[0] for z in rr) >= threshold:
            candidates.append(q)
    if candidates:
        return {"relation": "shared_standalone_component",
                "full_score": full, "components": candidates}
    return None


def build_normalizer(relations, rank, threshold, base_normalize):
    vocabulary = {r.target: r.vocabulary for r in relations}
    memo, events = {}, {}
    def normalize(result, a, b):
        base_normalize(result, a, b)
        if result.get("hard"):
            return
        kept = []
        for field, x, y, penalty in result["soft"]:
            if field not in vocabulary:
                kept.append((field, x, y, penalty))
                continue
            key = (field, *sorted((x, y)))
            if key not in memo:
                memo[key] = description_relation(field, x, y, vocabulary[field], rank, threshold)
            evidence = memo[key]
            if evidence is None:
                kept.append((field, x, y, penalty))
                continue
            result["penalty"] -= penalty
            event = dict(pair=(a, b), filter=field, x=x, y=y,
                         penalty_neutralized=penalty, **evidence)
            events[(a, b, field, x, y)] = event
            result.setdefault("compatible_descriptions", []).append(event)
        result["soft"] = kept
        result["penalty"] = max(0., result["penalty"])
    return normalize, events


def preserve_prior_hard_conflict(result, prior):
    """A descriptive relation cannot invalidate an earlier current-job hard veto.

    This is not an evaluation-label guard: prior is the preceding live
    matching pass over the same input. Keep both sets of evidence.
    """
    if not prior or prior.get("status") != "hard_conflict":
        return result
    hard = list(result.get("hard", ()))
    for conflict in prior.get("hard", ()):
        if conflict not in hard:
            hard.append(conflict)
    return dict(result, hard=hard, status="hard_conflict")


def build_pair_postprocessor(relations, raw, signatures, idf, rank, threshold, idf_cap):
    """Score direct cross-field descriptions without remapping the catalog.

    Only already eligible pairs may receive evidence. Shared standalone
    components remain diagnostic because they can conceal incompatible
    qualifiers. No matched-attribute aliases are emitted for publication.
    """
    memo, events = {}, {}
    relations = tuple(relations)

    def post(a, b, result):
        if result.get("status") != "eligible" or result.get("hard") or result.get("variant_unknown"):
            return result
        sa, sb = signatures.get(a, {}), signatures.get(b, {})
        if (not sa.get("known") or not sb.get("known")
                or not sa.get("anchor") or sa.get("anchor") != sb.get("anchor")):
            return result
        matched = {f for f, _, _ in result.get("matched", ())}
        scored_values = {v for _, values, _ in result.get("matched", ()) for v in values}
        blocked = matched | {f for f, *_ in result.get("soft", ())}
        left, right = raw.get(a, {}), raw.get(b, {})
        points = 0.
        evidence_fields = set()
        for relation in relations:
            f, g = relation.target, relation.source
            if f in blocked or g in blocked or f[0] != g[0]:
                continue
            # Both sides must provide one direct observation in distinct
            # related fields. Multiple representations are not extra votes.
            choices = []
            for aa, bb in ((left, right), (right, left)):
                va, vb = aa.get(f, ()), bb.get(g, ())
                if len(va) == len(vb) == 1 and not aa.get(g) and not bb.get(f):
                    choices.append((next(iter(va)), next(iter(vb))))
            if len(choices) != 1:
                continue
            x, y = choices[0]
            if x in scored_values or y in scored_values or not isinstance(x, str) or not isinstance(y, str):
                continue
            tx, ty = tokens(x), tokens(y)
            if not tx or not ty or not any(t.isalpha() for t in tx + ty):
                continue
            if set(tx + ty) & (NEGATIONS | FALSE_VALUES | {"not"}):
                continue
            key = (f, g, x, y)
            if key not in memo:
                memo[key] = ({"relation": "exact_cross_field"} if x == y
                             else description_relation(f, x, y, relation.vocabulary, rank, threshold))
            evidence = memo[key]
            if not evidence or evidence["relation"] == "shared_standalone_component":
                continue
            value = min(idf_cap, idf.get((f, x), 0.), idf.get((g, y), 0.))
            if value <= 0:
                continue
            points += value
            blocked.update((f, g))
            evidence_fields.update((f, g))
            scored_values.update((x, y))
            events[min(a,b), max(a,b), f, g] = dict(pair=(a,b), fields=(f,g),
                values=(x,y), points=value, **evidence)
        if not points:
            return result
        positive = result["positive"] + points
        penalty = result["penalty"]
        return dict(result, positive=positive, score=positive-penalty,
                    ratio=positive/(positive+penalty), description_compatibility_points=points,
                    description_compatibility_fields=tuple(sorted(evidence_fields)))

    return post, events
