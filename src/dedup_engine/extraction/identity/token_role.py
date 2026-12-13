"""Current-job anchored and substitution-based token-role proposals."""
from collections import defaultdict
from types import MappingProxyType
from dedup_engine.extraction.identity.v2 import KEYS
from dedup_engine.extraction.identity.previous.adaptive_brand_model import find
from dedup_engine.extraction.identity.brand_slots import BrandSlotSnapshot

def token_role(ctx, family=True):
    aa,oo=ctx.adapted,ctx.observations
    tok,key,slug=ctx.tok,ctx.key,ctx.slug
    clean=[r for r,f in aa if not f['brand'][1] and not f['model'][1] and r['category'] is not None and r['store'] is not None]
    ss=BrandSlotSnapshot(clean)
    # Learn slot prefixes from anchored models using diverse intervening spans.
    prefix_support=defaultdict(set)
    for r,f in aa:
        if r['category'] is None or r['store'] is None or f['brand'][1] or f['model'][1]:continue
        t=tok(r['title']); m=tok(f['model'][0] or '')
        hits=find(t,m) if m else []
        if len(hits)!=1:continue
        pre=t[:hits[0]]
        for j in range(1,len(pre)):
            b=pre[j:]
            if b and any(c.isalpha() for w in b for c in w):
                prefix_support[r['category'],r['store'],pre[:j]].add((b,m))
    prefixes=defaultdict(set)
    for cat,store,pre in ss.slots:prefixes[cat,store].add(pre)
    for (cat,store,pre),pairs_ in prefix_support.items():
        if len({b for b,m in pairs_})>=2 and len({m for b,m in pairs_})>=2:
            prefixes[cat,store].add(pre)
    frozen_prefixes=MappingProxyType({k:frozenset(v) for k,v in prefixes.items()})
    # A span is supported by different Model labels or different literal
    # following tokens; multiple identical offers are not extra evidence.
    # Preserve competing spans rather than greedily taking the longest.
    learned=defaultdict(lambda:{'models':set(),'suffix_heads':set(),'stores':set(),'contexts':set(),'prefixes':set()})
    role_obs=[]
    for (r,f),o in zip(aa,oo):
        t=tok(r['title']);m=tok(f['model'][0] or '')
        cat,store=r['category'],r['store']
        hits=find(t,m) if m else []
        pref=[p for p in frozen_prefixes.get((cat,store),()) if t[:len(p)]==p and len(t)>len(p)+1]
        # Cross-store-supported prefix takes precedence over a nested
        # boundary learned inside a known occupant.
        sp=ss.propose(r)
        p=sp.prefix if sp.candidate and sp.prefix in pref else (min(pref,key=lambda v:(len(v),v)) if pref else None)
        b=()
        anchored=False
        if p is not None:
            rest=t[len(p):]
            if len(hits)==1 and hits[0]>len(p):
                span=t[len(p):hits[0]]
                if any(c.isalpha() for w in span for c in w):
                    b=span;anchored=True
            elif len(rest)>1 and any(c.isalpha() for c in rest[0]):
                b=rest[:1]
        if f['brand'][1] or f['model'][1] or o['brand_status']=='BRAND_CONFLICT' or cat is None or store is None:
            b=()
        tail=t[len(p)+len(b):] if p is not None and b else ()
        role_obs.append((cat,store,p,b,anchored,tail))
        if not b or not tail:continue
        d=learned[cat,b]
        d['stores'].add(store);d['contexts'].add(tail)
        d['prefixes'].add((store,p));d['suffix_heads'].add(tail[0])
        if anchored:d['models'].add(m)
    learned=MappingProxyType({k:MappingProxyType({f:frozenset(v) for f,v in d.items()}) for k,d in learned.items()})
    # Substitution: different spans in same learned slot, each with
    # their own distinct model/continuation evidence, not just frequency.
    substitutions=defaultdict(set)
    for (cat,b),d in learned.items():
        if len(d['models'])>=2 or len(d['suffix_heads'])>=2:
            for st,p in d['prefixes']:substitutions[cat,st,p].add(b)
    substitutions=MappingProxyType({k:frozenset(v) for k,v in substitutions.items()})
    pred=[];details=[]
    for (r,f),o,(cat,store,p,b,anchored,tail) in zip(aa,oo,role_obs):
        t=tok(r['title']);u=slug(r)
        old=tok(o['brand_candidate'] or '');e=o['candidate_evidence']
        options=set()
        if b:options.add(b)
        # Recover longer anchored brand spans only when literal, unique,
        # and independently supported by distinct Model labels.
        if p is not None and not anchored:
            for (c,span),d in learned.items():
                if c==cat and len(d['models'])>=2 and t[len(p):len(p)+len(span)]==span and len(t)>len(p)+len(span):
                    options.add(span)
        # Learned nonliteral family recovery is optional, not universal.
        family_owner=ss.aliases.get((cat,b[0])) if family and len(b)==1 else None
        if family_owner:options={tok(family_owner[0])}
        # Favor no guessed segmentation when two supported spans disagree.
        if len(options)>1:
            longer={s for s in options if len(learned.get((cat,s),{}).get('models',()))>=2}
            if len(longer)==1 and all(s==next(iter(longer))[:len(s)] for s in options):options=longer
        chosen=next(iter(options)) if len(options)==1 else ()
        d=learned.get((cat,chosen),{})
        stable=len(d.get('models',()))>=2 or (len(d.get('suffix_heads',()))>=2 and len(d.get('stores',()))>=2)
        substitution=len(substitutions.get((cat,store,p),()))>=2
        literal=bool(chosen and len(find(t,chosen))==1)
        model=tok(f['model'][0] or '')
        overlap=bool(model and chosen and find(model,chosen))
        spec_overlap=[]
        if chosen:
            for k,v in r['attrs'].items():
                if key(k) not in KEYS['brand']|KEYS['model'] and isinstance(v,str) and tok(v)==chosen:
                    spec_overlap.append(key(k))
        valid=bool(chosen and o['brand_status']!='BRAND_CONFLICT' and not f['brand'][1] and o['brand_representation']!='representation_disagreement' and e['resolution']!='ambiguous')
        # Distinct independent observational patterns, not confidence probability.
        supported=valid and not overlap and (literal or bool(family_owner)) and ((stable and substitution) or (anchored and substitution))
        val=' '.join(chosen) if supported else None
        pred.append(o['brand'] or val)
        details.append({'candidate':' '.join(chosen) if chosen else None,'stable':stable,'substitution':substitution,'anchored':anchored,'literal':literal,'family_relation':bool(family_owner),'model_overlap':overlap,'attribute_equalities':sorted(spec_overlap),'other_model_count':len(d.get('models',())),'suffix_head_count':len(d.get('suffix_heads',())),'stores':len(d.get('stores',())),'old_agrees':bool(chosen and chosen==old),'eligible':bool(o['brand'] or val)})
    return pred,details

