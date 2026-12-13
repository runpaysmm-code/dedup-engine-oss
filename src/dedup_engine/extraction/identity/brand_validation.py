"""Conservative evidence validation layered on the previous detector.
No brand-name or descriptive-word dictionary; no AI calls.
"""
from collections import defaultdict
from dataclasses import dataclass, asdict
from .brand_detection import BrandDetector, Brand, structured
from .previous.adaptive_brand_model import tok, norm, label, find, BRAND_KEYS, MODEL_KEYS

@dataclass
class Evidence:
    result: Brand
    noise: tuple = ()
    model_boundaries: int = 0
    cross_store_model: bool = False
    grade: str = 'none'

class ValidatedDetector:
    def __init__(self, train, batch=(), *, reference_rows=None, allow_unreviewed_inference=True):
        # Incremental runs can keep the existing reference snapshot frozen.
        # A cold-start can abstain on all unreviewed inferred brands.
        self.allow_unreviewed_inference=allow_unreviewed_inference
        reference = train if reference_rows is None else reference_rows
        self.base = BrandDetector(reference, batch)
        self.noise = defaultdict(set)
        self.prefix_noise = defaultdict(set)
        self.store_models = defaultdict(set)
        # Learn descriptor evidence only outside the brand slot of reference rows.
        for r in train:
            p = self.base.known(r)
            if not p or not p.brand: continue
            b=tok(p.brand); t=tok(r['title']); m=label(r)
            hits=find(t,m); bh=find(t,b)
            if len(hits)==1 and len(bh)==1 and bh[0]<hits[0]:
                for w in set(t[hits[0]+len(m):]):
                    if w.isalpha(): self.noise[w].add(p.brand)
            # An explicit structured brand provides an independent position anchor.
            explicit,conflict=structured(r)
            if explicit and not conflict and len(find(t,explicit))==1:
                end=find(t,explicit)[0]; pre=t[:end]; prefix=self.base.prefix(pre)
                if prefix:
                    for w in set(pre[len(prefix):]):
                        if w.isalpha():self.prefix_noise[w].add(' '.join(explicit))
        protected={w for b in self.base.base.brands for w in b}|self.base.model_words
        self.noise_words={w for w,bs in self.noise.items() if len(bs)>=2 and w not in protected}
        self.prefix_noise_words={w for w,bs in self.prefix_noise.items() if len(bs)>=2 and w not in protected}
        for r in batch:
            c=self.base.anchor(r); m=label(r); store=r.get('store')
            if c and m and store is not None:
                self.store_models[c,m].add(store)

    def extract(self,row):
        p=self.base.extract(row)
        if p.status=='BRAND_INFERRED' and not self.allow_unreviewed_inference:
            return Evidence(Brand(candidate=p.brand,status='BRAND_CANDIDATE',source=p.source,reason='unreviewed_reference_inference'),grade='unreviewed_reference')
        if p.status in {'BRAND_CONFIRMED','BRAND_INFERRED','BRAND_CONFLICT','NO_BRAND'}:
            return Evidence(p, grade='existing_evidence' if p.brand else 'none')
        c=tok(p.brand or p.candidate or '')
        # Preserve a multi-token boundary if a component overlaps a spec word.
        # A partial brand would be misleading; keep the full phrase for review only.
        t=tok(row['title']); pref=self.base.prefix(t); m=label(row); hits=find(t,m)
        raw=t[len(pref):hits[0]] if pref and len(hits)==1 and hits[0]>len(pref) else ()
        if len(raw)>1 and len(raw)<=3 and c==raw[:1] and not self.base.safe(raw) and all(w.isalpha() and len(w)>=2 for w in raw) and any(self.base.safe((w,)) for w in raw):
            return Evidence(Brand(candidate=' '.join(raw),status='BRAND_CANDIDATE',source='ambiguous_multitoken_boundary',reason='full_boundary_overlaps_spec_or_model_token'),grade='ambiguous_multi_token')
        noise=tuple(w for w in c if w in self.noise_words or w in self.prefix_noise_words)
        if noise:
            return Evidence(Brand(reason='learned_descriptor_overlap'),noise=noise,grade='rejected_noise')
        support=p.support_models
        cross=len(self.store_models.get((c,label(row)), ()))>=2
        grade='cross_store_model_boundary' if cross else 'multiple_model_boundaries' if support>=2 else 'single_model_boundary' if self.base.anchor(row) else 'position_only'
        # Repeated structural evidence is not independent proof that a word is a brand.
        return Evidence(Brand(candidate=' '.join(c),status='BRAND_CANDIDATE',source=p.source,support_models=support,reason='independent_brand_confirmation_required'),model_boundaries=support,cross_store_model=cross,grade=grade)
