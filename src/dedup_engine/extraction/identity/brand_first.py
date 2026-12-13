"""Brand-first entry point: model extraction is optional, structural hints are not proof."""
from dataclasses import asdict
from .brand_slots import BrandSlotSnapshot
from .v22 import EngineV22


class BrandFirstEngine(EngineV22):
    def __init__(self, reference, batch=()):
        reference = list(reference)
        batch = list(batch)
        self.brand_slots = BrandSlotSnapshot(reference)
        super().__init__(reference, batch)

    def propose_brand(self, row):
        """Title-only brand evidence without invoking model extraction."""
        return self.brand_slots.propose(row)

    def extract(self, row):
        result = super().extract(row)
        proposal = self.propose_brand(row)
        result["structural_brand_audit"] = asdict(proposal)
        # Existing structured/learned evidence and conflicts retain
        # priority. A positional proposal cannot authorize any merge or filter.
        if result["brand_status"] == "NO_BRAND" and proposal.candidate:
            result.update(brand=None, brand_candidate=proposal.candidate,
                          brand_status="BRAND_CANDIDATE", brand_reason=proposal.reason,
                          filter_eligible=False, hard_brand_guard=False)
            if result.get("original_model") and not result.get("model_candidate"):
                result["model_candidate"] = result["original_model"]
                result["model_status"] = "MODEL_CANDIDATE_BRAND_UNCONFIRMED"
            elif not result.get("model_candidate"):
                result["model_status"] = "MODEL_UNKNOWN"
        return result
