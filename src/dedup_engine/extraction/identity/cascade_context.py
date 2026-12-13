"""Run-local pure normalization cache and observation reuse for Brand cascade."""
from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok
from dedup_engine.extraction.identity.v2 import key
from dedup_engine.extraction.identity.brand_evidence import slug


class CascadeContext:
    def __init__(self, adapted, observations, *, cache_enabled=True, prefix_validation=True, max_cache=32768):
        if len(adapted) != len(observations):
            raise ValueError("Identity observations must align with offers")
        self.adapted = adapted
        self.observations = observations
        self.prefix_validation = prefix_validation
        self.max_cache = max_cache if cache_enabled else 0
        self._tokens, self._keys, self._slugs = {}, {}, {}

    def _memo(self, cache, value, compute):
        if not isinstance(value, str) or not self.max_cache:
            return compute()
        if value in cache:
            return cache[value]
        result = compute()
        if len(cache) < self.max_cache:
            cache[value] = result
        return result

    def tok(self, value):
        return self._memo(self._tokens, value, lambda: tok(value))

    def key(self, value):
        return self._memo(self._keys, value, lambda: key(value))

    def slug(self, row):
        return self._memo(self._slugs, row.get("url_product"), lambda: slug(row))

    def close(self):
        self._tokens.clear()
        self._keys.clear()
        self._slugs.clear()
        self.adapted = self.observations = ()
