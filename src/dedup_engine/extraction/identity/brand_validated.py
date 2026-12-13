"""Optional brand evidence validation; Model is not required."""
from dataclasses import asdict
from .brand_first import BrandFirstEngine
from .brand_evidence import BrandEvidenceSnapshot


class BrandValidatedEngine(BrandFirstEngine):
    def __init__(self, reference, batch=()):
        reference=list(reference)
        batch=list(batch)
        super().__init__(reference,batch)
        self.brand_evidence=BrandEvidenceSnapshot(reference)

    def extract(self,row):
        result=super().extract(row)
        evidence=self.brand_evidence.validate(row)
        result["brand_validation_audit"]=asdict(evidence)
        # Only a missing structured Brand can benefit from the corroborated
        # reference route. Preserve all conflicts and existing identity labels.
        if (result["brand_status"]=="BRAND_CANDIDATE"
                and result["brand_candidate"]==evidence.candidate
                and evidence.filter_eligible):
            result.update(brand=evidence.candidate, brand_candidate=None,
                          brand_status="BRAND_HIGH_CONFIDENCE",
                          brand_reason=evidence.grade,
                          filter_eligible=True, hard_brand_guard=False)
            # Model remains unconfirmed, independently of Brand.
        return result
