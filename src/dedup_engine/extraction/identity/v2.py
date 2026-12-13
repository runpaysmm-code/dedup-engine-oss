"""V2 experimental wrapper around frozen V1. No production writes or AI calls."""
from collections import defaultdict, Counter
from dataclasses import asdict
import re, unicodedata
from .unified import UnifiedEngine, soft_key
from .previous.adaptive_brand_model import tok, norm, find

# Global identity attribute aliases approved by the user.
# No vendor-specific aliases or product-feature vocabulary are supplied by the engine.
from dedup_engine.config.global_config import BRAND_SPEC_KEYS, MODEL_SPEC_KEYS, INVALID_VALUES, INVALID_BRAND_VALUES

def key(s):
    return ' '.join(norm(unicodedata.normalize('NFKC',str(s))).split())

KEYS = {'brand': {key(s) for s in BRAND_SPEC_KEYS}, 'model': {key(s) for s in MODEL_SPEC_KEYS}}
# Global missing-value normalization, exact full-value comparisons.
GLOBAL_INVALID_VALUES = frozenset(INVALID_VALUES)
INVALID_BY_KIND = {"brand": frozenset(key(v) for v in INVALID_VALUES | INVALID_BRAND_VALUES), "model": frozenset(key(v) for v in INVALID_VALUES)}

def valid(v,kind):
    return (isinstance(v,str) and bool(tok(v)) and key(v) not in INVALID_BY_KIND[kind] and not re.fullmatch(r'[-–—\s]+',key(v)))

def scope(row):
    return (row.get('category'),row.get('store'))

def scan(row,kind,*,aliases=()):
    allowed=KEYS[kind]|set(aliases)
    records=[{'key':k,'raw_value':v,'source':'seed' if key(k) in KEYS[kind] else 'learned_alias','valid':valid(v,kind)} for k,v in row['attrs'].items() if key(k) in allowed]
    groups=defaultdict(list)
    for a in records:
        if a['valid']: groups[key(a['raw_value'])].append(a)
    return {'value':next(iter(groups)) if len(groups)==1 else None,'conflict':len(groups)>1,'records':records,'seed':len(groups)==1 and any(a['valid'] and a['source']=='seed' for a in records)}

class AttributeDiscovery:
    """Learn from explicit seed co-occurrence on reference only. No self-training."""
    def __init__(self,reference,*,min_values=3):
        self.aliases=defaultdict(set);self.audit=[]
        for kind in ('brand','model'):
            stats=defaultdict(lambda:{'values':set(),'good':0,'bad':0,'unpaired':0})
            for row in reference:
                sc=scope(row)
                if None in sc:continue
                seed=scan(row,kind)
                for k,v in row['attrs'].items():
                    nk=key(k)
                    if nk in KEYS['brand']|KEYS['model'] or not valid(v,kind):continue
                    st=stats[sc,nk]
                    if seed['conflict']:st['bad']+=1;continue
                    if seed['value'] is None:st['unpaired']+=1;continue
                    target=key(v)
                    if target==seed['value'] and len(find(tok(row['title']),tok(v)))==1:
                        st['good']+=1;st['values'].add(target)
                    else:st['bad']+=1
            for (sc,nk),s in sorted(stats.items(),key=lambda x:str(x[0])):
                accepted=len(s['values'])>=min_values and not s['bad']
                # Observational equality is not proof of attribute semantics.
                # Preserve proposals for audit, never automatically promote to structured identity.
                if s['good'] or accepted:self.audit.append({'kind':kind,'scope':list(sc),'key':nk,'distinct_values':len(s['values']),'matches':s['good'],'mismatches':s['bad'],'unpaired':s['unpaired'],'accepted':False,'candidate':accepted,'reason':'observational_only' if accepted else 'insufficient_or_conflicting_evidence'})
        # A key cannot be both brand and model in the same scope.
        for kind,sc in list(self.aliases):
            both=self.aliases['brand',sc]&self.aliases['model',sc]
            if both:
                self.aliases['brand',sc]-=both;self.aliases['model',sc]-=both
                for a in self.audit:
                    if tuple(a['scope'])==sc and a['key'] in both:a['accepted']=False;a['reason']='ambiguous_attribute_role'
    def get(self,row,kind):return self.aliases.get((kind,scope(row)),set())

class EngineV2:
    def __init__(self,reference,batch=(),*,adaptive=True):
        self.discovery=AttributeDiscovery(reference if adaptive else [])
        self.trusted_brands=set()
        self.trusted_families=defaultdict(set)
        for r in reference:
            b=scan(r,'brand');m=scan(r,'model')
            if b['value'] and b['seed'] and not b['conflict']:
                self.trusted_brands.add(b['value'])
                if m['value'] and m['seed'] and len(tok(m['value']))>1:
                    self.trusted_families[tok(m['value'])[0],b['value']].add(m['value'])
        # Never feed conflicting fields or invalid seed values into V1 learning.
        ref=[self.prepare(r)[0] for r in reference if not any(self.fields(r)[k]['conflict'] for k in ('brand','model'))]
        incoming=[self.prepare(r)[0] for r in batch]
        self.base=UnifiedEngine(ref,incoming,allow_unreviewed_inference=True)
    def fields(self,row):
        return {k:scan(row,k,aliases=self.discovery.get(row,k)) for k in ('brand','model')}
    def prepare(self,row):
        f=self.fields(row)
        attrs={k:v for k,v in row['attrs'].items() if all(key(k) not in KEYS[t]|self.discovery.get(row,t) for t in ('brand','model'))}
        for k,canonical in [('brand','Brand'),('model','Model')]:
            if f[k]['value'] and not f[k]['conflict']:attrs[canonical]=f[k]['value']
        return {**row,'attrs':attrs},f
    def extract(self,row):
        clean,f=self.prepare(row); bfield,mfield=f['brand'],f['model']
        p=self.base.extract(clean); name=p.brand or p.brand_candidate
        status='NO_BRAND';reason='no_evidence';guard=False;brand=None;candidate=None
        title=tok(row['title']);prefix=self.base.detector.base.prefix(title);rest=title[len(prefix):]
        trusted_slots={v:v for v in self.trusted_brands}
        slot_hits=[(tok(a),v) for a,v in trusted_slots.items() if rest[:len(tok(a))]==tok(a)]
        slot=None; ambiguous_slot=False; longest=0
        if slot_hits:
            longest=max(len(a) for a,v in slot_hits);vs={v for a,v in slot_hits if len(a)==longest}
            if len(vs)==1:slot=next(iter(vs))
            else:ambiguous_slot=True
        # A known current-job brand slot may resolve an otherwise unknown model boundary.
        if bfield['value'] and slot==bfield['value'] and not mfield['value'] and (p.model_status=='MODEL_UNKNOWN_BOUNDARY' or longest>len(tok(slot))):
            alt={**clean,'attrs':{k:v for k,v in clean['attrs'].items() if k!='Brand'}}
            q=self.base.extract(alt)
            if q.brand==slot:p=q
        if ambiguous_slot or bfield['conflict'] or (bfield['value'] and slot and slot!=bfield['value']):
            status='BRAND_CONFLICT';reason='conflicting_structured_values_or_learned_slot'
        elif bfield['value']:
            brand=bfield['value'];status='BRAND_CONFIRMED' if bfield['seed'] else 'BRAND_HIGH_CONFIDENCE';guard=False;reason='structured_observation_unverified'
        elif slot:
            brand=slot;status='BRAND_HIGH_CONFIDENCE';reason='learned_title_slot'
        elif name and p.brand_status=='BRAND_INFERRED':
            n=key(name); source=p.brand_audit['result']['source']
            direct=source=='learned_brand' and n in self.trusted_brands
            family=source=='learned_family' and bool(rest) and len(self.trusted_families.get((rest[0],n),()))>=2 and len({v for (fam,v),ms in self.trusted_families.items() if fam==rest[0] and ms})==1
            if direct or family:
                brand=n;status='BRAND_HIGH_CONFIDENCE';reason='trusted_reference'
            else:candidate=n;status='BRAND_CANDIDATE';reason='unreviewed_historical_inference'
        elif name:candidate=key(name);status='BRAND_CANDIDATE';reason='insufficient_independent_evidence'
        elif p.brand_status=='BRAND_CONFLICT':status='BRAND_CONFLICT';reason='v1_conflict'
        original=mfield['value'] if not mfield['conflict'] else None
        model=None;model_candidate=None;model_status=p.model_status
        if mfield['conflict']:model_status='MODEL_ATTRIBUTE_CONFLICT'
        elif status=='BRAND_CONFLICT':model_status='BRAND_CONFLICT'
        elif not (brand or candidate):model_status='NO_BRAND'
        elif original:
            if brand:model=original;model_status='MODEL_ATTRIBUTE' if mfield['seed'] else 'MODEL_ATTRIBUTE_LEARNED_ALIAS'
            else:model_candidate=original;model_status='MODEL_CANDIDATE_BRAND_UNCONFIRMED'
        elif candidate:
            model_candidate=p.model or p.model_candidate
            if model_candidate:model_status='MODEL_CANDIDATE_BRAND_UNCONFIRMED'
        else:
            model=p.model;model_candidate=p.model_candidate
            # An alias candidate must never silently become a verified model.
            if model is None and model_candidate and p.model_status=='MODEL_CANDIDATE_BRAND_UNCONFIRMED':model_status='MODEL_CANDIDATE_REVIEW'
        return {'brand':brand,'brand_candidate':candidate,'brand_status':status,'filter_eligible':bool(brand),'hard_brand_guard':bool(guard and brand),'brand_reason':reason,'model':model,'model_candidate':model_candidate,'model_status':model_status,'original_model':original,'original_model_display':next((a['raw_value'] for a in mfield['records'] if a['valid']),None) if original else None,'attribute_audit':f,'v1_audit':asdict(p)}

def reject(a,b):
    return bool(a['hard_brand_guard'] and b['hard_brand_guard'] and a['brand'] and b['brand'] and a['brand']!=b['brand'])
