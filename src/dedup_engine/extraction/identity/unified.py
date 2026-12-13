"""Experimental integration. No merges, no AI, no external identity input."""
from dataclasses import dataclass, asdict
from .previous.adaptive_brand_model import tok, norm, label, find, BRAND_KEYS, MODEL_KEYS, value
from .brand_validation import ValidatedDetector
from .brand_detection import structured

@dataclass
class UnifiedResult:
    brand: str | None
    brand_candidate: str | None
    brand_status: str
    model: str | None
    model_candidate: str | None
    model_status: str
    original_model: str | None
    hard_brand_guard: bool
    brand_audit: dict
    model_audit: dict

class UnifiedEngine:
    def __init__(self, reference, batch=(), *, allow_unreviewed_inference=False):
        # Only a frozen reference is used for learning. Incoming rows are evidence, not trusted reference.
        self.detector=ValidatedDetector(reference,batch,reference_rows=reference,allow_unreviewed_inference=allow_unreviewed_inference)
        self.model_engine=self.detector.base.base
    def extract(self,row):
        ev=self.detector.extract(row); b=ev.result
        name=b.brand or b.candidate
        t=tok(row['title']); orig=' '.join(label(row)) or None
        start=None; brand=tok(name or '')
        if name:
            p=self.detector.base.prefix(t); rest=t[len(p):]
            if b.source=='attribute':
                explicit,_=structured(row); hits=find(t,explicit)
                if len(hits)==1: start=hits[0]+len(explicit)
            elif rest[:len(brand)]==brand: start=len(p)+len(brand)
            else:
                loc,i,_=self.model_engine.locate_brand(t,{k:v for k,v in row['attrs'].items() if norm(k) not in BRAND_KEYS})
                if loc==brand: start=i
        # Do not re-run brand discovery in model extraction. Do not invent a boundary.
        m=self.model_engine.extract(row,resolved_brand=(brand if start is not None else None,start or 0,b.source))
        model=None; candidate=None; status=m.status
        if not name:
            status='NO_BRAND'; # Preserve original attribute separately; no commercial key.
        elif orig:
            if b.brand:model=orig;status='MODEL_ATTRIBUTE'
            else:candidate=orig;status='MODEL_CANDIDATE_BRAND_UNCONFIRMED'
        elif start is None:status='MODEL_UNKNOWN_BOUNDARY'
        elif b.candidate and not b.brand:
            candidate=m.model or m.candidate
            status='MODEL_CANDIDATE_BRAND_UNCONFIRMED' if candidate else m.status
        else:
            model=m.model;candidate=m.candidate if m.model is None else None
            # An unexpected leading fragment before a known model may be an alias
            # or descriptor. Retain for review, never silently promote or truncate.
            if model and m.status=='MODEL_DISCOVERED' and start is not None:
                mt=tok(model)
                if any(i>0 for anchor in self.model_engine.models.get(brand,()) for i in find(mt,anchor)):
                    candidate=model;model=None;status='MODEL_CANDIDATE_REVIEW';m.evidence='unexpected_leading_fragment_before_known_model'

        return UnifiedResult(b.brand,b.candidate,b.status,model,candidate,status,orig,bool(b.hard_guard and b.brand and not b.candidate),asdict(ev),asdict(m))

def hard_reject(a,b):
    return bool(a.hard_brand_guard and b.hard_brand_guard and a.brand and b.brand and a.brand!=b.brand)

def soft_key(r):
    b=r.brand or r.brand_candidate; m=r.model or r.model_candidate
    return (b,m) if b and m else None
