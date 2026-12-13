"""Experimental value equality policies. Semantic scores are proposals only."""
from dedup_engine.normalization import text_hygiene


def make_value_guard(previous_guard, mode="legacy", *, value_type=None, allowed_pairs=()):
    """Evidence mode retains only exact equality and learned identifier pairs.

    The learned identifier exceptions still require independent validation;
    they are inherited evidence, not guaranteed equivalence.
    """
    if mode == "legacy":
        return previous_guard
    if mode not in {"strict", "evidence"}:
        raise ValueError("Unknown equivalence mode")
    if mode == "evidence" and value_type is None:
        raise ValueError("Evidence mode requires a value classifier")
    learned = frozenset(allowed_pairs)

    def guard(field, left, right):
        if text_hygiene(left) == text_hygiene(right):
            return previous_guard(field, left, right)
        if mode == "strict":
            return False
        return (
            value_type(left) == value_type(right) == "identifier"
            and (field, *sorted((left, right))) in learned
            and previous_guard(field, left, right)
        )
    return guard


class DescriptiveTitleGate:
    """Do not turn a learned descriptive prefix into a missing raw field.

    A prefix role does not prove that two category labels are synonyms.
    Original structured observations and non-prefix title evidence remain
    unchanged. The snapshot is learned only from current titles.
    """
    def __init__(self, products):
        from dedup_engine.extraction.identity.brand_slots import BrandSlotSnapshot
        from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok
        self.tokenize = tok
        self.rows = [{"category": p.get("category_id"), "store": p.get("store_id"),
                      "title": p.get("title") or ""} for p in products]
        self.snapshot = BrandSlotSnapshot(self.rows)

    def prune(self, pid, found, original_fields):
        row = self.rows[pid]
        prefix = self.snapshot._prefix(row["category"], row["store"], self.tokenize(row["title"]))
        if not prefix:
            return found, 0
        output = {}
        removed = 0
        for field, values in found.items():
            if field in original_fields:
                output[field] = values
                continue
            # Remove an exact learned prefix only if it occurs nowhere else
            # in the title. Preserve tokens that could also describe a model.
            title = self.tokenize(row["title"])
            safe = set()
            for value in values:
                part = self.tokenize(value)
                positions = [i for i in range(len(title)-len(part)+1)
                             if part and title[i:i+len(part)] == part]
                if part == prefix and positions == [0]:
                    removed += 1
                else:
                    safe.add(value)
            if safe:
                output[field] = safe
        return output, removed
