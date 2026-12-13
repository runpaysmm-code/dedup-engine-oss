"""Run-local numeric model boundary proposals; never publish identity or merge."""
from collections import defaultdict
from types import MappingProxyType
import re
from .previous.adaptive_brand_model import TOKEN, norm, tok, find
from .v2 import key, KEYS, scan
from .v22 import EngineV22

QUANTITY = re.compile(r"([0-9]+)\s*([^\W\d_]+)", re.UNICODE)


def quantities(row):
    result = defaultdict(set)
    for field, raw in row["attrs"].items():
        if key(field) in KEYS["brand"] | KEYS["model"] or not isinstance(raw, str):
            continue
        m = QUANTITY.fullmatch(norm(raw).strip())
        if m:
            result[(int(m[1]), m[2])].add(key(field))
    return result


def observations(row, *, training=False):
    """Find exact title quantities supported by raw attributes; keep slash pairs atomic."""
    text = norm(row["title"])
    spans = list(TOKEN.finditer(text))
    attrs = quantities(row)
    for i, span in enumerate(spans):
        m = QUANTITY.fullmatch(span.group())
        width = 1
        if not m and i + 1 < len(spans) and text[span.end():spans[i+1].start()].isspace():
            m = QUANTITY.fullmatch(text[span.start():spans[i+1].end()])
            width = 2
        if not m:
            continue
        number, unit = int(m[1]), m[2]
        right = attrs.get((number, unit), set())
        if len(right) != 1:
            continue
        field = next(iter(right))
        if i and text[spans[i-1].end():span.start()].strip() == "/":
            left = spans[i-1].group()
            if not left.isdigit():
                continue
            fields = {(f, u) for (n,u), fs in attrs.items() if n == int(left) for f in fs if f != field}
            if training and len(fields) != 1:
                continue
            for lf, lu in sorted(fields):
                yield i-1, i+width, ("slash", lf, lu, field, unit, width)
        else:
            yield i, i+width, ("single", field, unit, width)


class NumericBoundarySnapshot:
    def __init__(self, rows, baseline, *, min_other_models=2):
        if min_other_models < 2:
            raise ValueError("Need at least two other distinct model anchors")
        support = defaultdict(set)
        protected = defaultdict(set)
        for row in rows:
            field = scan(row, "model")
            if field["value"] and not field["conflict"]:
                protected[row["category"]].add(tok(field["value"]))
        for row, result in zip(rows, baseline, strict=True):
            audit = result["v1_audit"]["model_audit"]
            prefix = tok(audit["removed_prefix"])
            anchor = tok(result["original_model"] or audit["known_anchor"] or "")
            title = tok(row["title"])
            if not anchor or not prefix or title[:len(prefix)] != prefix or title[len(prefix):len(prefix)+len(anchor)] != anchor:
                continue
            if anchor not in protected[row["category"]]:
                continue
            if result["brand_status"] == "BRAND_CONFLICT" or scan(row, "model")["conflict"]:
                continue
            # Only exact, immediately following, attribute-backed quantity spans teach.
            for start, end, pattern in observations(row, training=True):
                if start == len(prefix) + len(anchor):
                    support[row["category"],row["store"],pattern].add(anchor)
        self.support = MappingProxyType({k:frozenset(v) for k,v in support.items()})
        self.protected = MappingProxyType({k:frozenset(v) for k,v in protected.items()})
        self.min_other_models = min_other_models

    def propose(self,row,result):
        if result["original_model"] or result["model"] or result["brand_status"] == "BRAND_CONFLICT" or scan(row, "model")["conflict"] or not (result["brand"] or result["brand_candidate"]):
            return None, "existing_or_unresolved_identity"
        candidate = tok(result["model_candidate"] or "")
        audit = result["v1_audit"]["model_audit"]
        prefix = tok(audit["removed_prefix"])
        anchor = tok(audit["known_anchor"] or "")
        title = tok(row["title"])
        if not candidate or not prefix or title[:len(prefix)] != prefix or title[len(prefix):len(prefix)+len(candidate)] != candidate:
            return None, "unresolved_span"
        options = []
        for start, end, pattern in observations(row):
            cut = start-len(prefix)
            if not (len(anchor) <= cut < len(candidate)) or cut <= 0:
                continue
            short = candidate[:cut]
            if not any(any(c.isdigit() for c in t) for t in short):
                continue
            # Do not split any longer original model that matches the same title span.
            if any(len(m)>cut and title[len(prefix):len(prefix)+len(m)]==m for m in self.protected.get(row["category"],())):
                continue
            other = self.support.get((row["category"],row["store"],pattern),frozenset()) - {anchor, short}
            if len(other) < self.min_other_models:
                continue
            options.append((cut, pattern))
        if len(set(options)) != 1:
            return None, "no_unique_supported_boundary"
        cut, n = options[0]
        return " ".join(candidate[:cut]), "numeric_attribute_boundary"

class AdaptiveModelDiscovery:
    """Optional evaluator: train once from current-job offers, retain proposals only."""
    def __init__(self, rows):
        rows = list(rows)
        self.baseline = EngineV22(rows, rows)
        self.snapshot = NumericBoundarySnapshot(rows, [self.baseline.extract(row) for row in rows])

    def extract(self,row):
        original = self.baseline.extract(row)
        proposal, reason = self.snapshot.propose(row, original)
        if proposal is None:
            return original
        return {**original, "model_candidate":proposal,
                "numeric_boundary_reason":reason}
