"""Current-job cold-start structure and nested-role proposals; candidate only."""
from collections import defaultdict
from types import MappingProxyType
from dedup_engine.extraction.identity.v2 import KEYS
from dedup_engine.extraction.identity.previous.adaptive_brand_model import find
from dedup_engine.extraction.identity.prefix_validation import nested_prefix_risks

def cold_start(ctx):
    adapted,existing=ctx.adapted,ctx.observations
    tok,key,slug=ctx.tok,ctx.key,ctx.slug
    # Ignore duplicate titles for structure; exclude conflicting Brand
    # records from training. Model is not a prerequisite.
    nodes=defaultdict(lambda:defaultdict(set))
    titles=defaultdict(set)
    for r,f in adapted:
        scope=(r['category'],r['store']);t=tok(r['title'])
        if None in scope or f['brand'][1] or len(t)<3:continue
        titles[scope].add(t)
        for j in range(len(t)-1):
            nodes[(*scope,t[:j])][t[j]].add(t[j+1])
    # Earliest branch after shared prefix. Root with no prefix is allowed
    # only if independently aligned with another prefix, not by frequency.
    prefixes=defaultdict(set)
    for scope,ts in titles.items():
        if len(ts)<3:continue
        common=()
        for j in range(1,min(map(len,ts))):
            v={t[:j] for t in ts}
            if len(v)!=1:break
            common=next(iter(v))
        if common and len(nodes[(*scope,common)])>=2:
            prefixes[scope].add(common)
    # Match nested or parallel prefixes via at least two shared heads
    # with aligned literal next tokens. Do not descend through a head
    # that is already an independently supported occupant.
    for scope in sorted(titles,key=str):
        candidates=sorted((p for c,s,p in nodes if (c,s)==scope and len(nodes[c,s,p])>=2),key=lambda p:(len(p),p))
        changed=True
        while changed:
            changed=False
            for p in candidates:
                if p in prefixes[scope]:continue
                for base in sorted(prefixes[scope],key=lambda x:(len(x),x)):
                    a=nodes[(*scope,base)];b=nodes[(*scope,p)]
                    aligned={w for w in a.keys()&b.keys() if a[w]&b[w]}
                    if len(aligned)<2:continue
                    # A nested prefix is allowed only if the traversed
                    # token is not one of the independently aligned heads.
                    if p[:len(base)]==base and len(p)>len(base) and p[len(base)] in aligned:continue
                    if any(p[:len(q)]==q and len(p)>len(q) and p[len(q)] in set(nodes[(*scope,q)])&aligned for q in prefixes[scope]):continue
                    prefixes[scope].add(p);changed=True;break
    risks = nested_prefix_risks([(r, f['brand'][1]) for r, f in adapted], nodes, prefixes, tok=tok, slug=slug) if ctx.prefix_validation else frozenset()
    frozen_prefixes=MappingProxyType({k:tuple(sorted(v,key=lambda p:(-len(p),p))) for k,v in prefixes.items()})
    def cut(t,scope):
        return next((p for p in frozen_prefixes.get(scope,()) if t[:len(p)]==p and len(t)>=len(p)+2),None)
    # Derive specification alignment from exact values in the original
    # titles. Strip only a uniquely located suffix span of at least two
    # tokens, never the putative Brand token. No commercial or attribute
    # value whitelist. Single numeric tokens are too ambiguous to strip.
    def cleaned_tail(r,t,p,b):
        start=len(p)+len(b)
        mask=set()
        for k,v in r['attrs'].items():
            if key(k) in KEYS['brand']|KEYS['model'] or not isinstance(v,str):continue
            span=tok(v);hits=find(t,span) if len(span)>=2 else []
            if len(hits)==1 and hits[0]>=start:
                mask.update(range(hits[0],hits[0]+len(span)))
        return tuple(x for i,x in enumerate(t) if i>=start and i not in mask),len(mask)
    data=defaultdict(lambda:{'next':set(),'contexts':set(),'clean':set(),'prefixes':set(),'urls':set()})
    direct=defaultdict(set);bare=defaultdict(set)
    staged=[]
    for r,f in adapted:
        scope=(r['category'],r['store']);t=tok(r['title']);p=cut(t,scope)
        b=t[len(p):len(p)+1] if p is not None else ()
        if f['brand'][1] or not b or not any(ch.isalpha() for ch in b[0]):b=()
        tail,removed=cleaned_tail(r,t,p,b) if b else ((),0)
        u=slug(r)
        url=bool(b and len(find(u,b))==1)
        staged.append((scope,p,b,tail,url,removed))
        if not b or not tail:continue
        d=data[scope,b];d['next'].add(tail[0]);d['contexts'].add(t[len(p)+1:]);d['clean'].add(tail);d['prefixes'].add(p)
        if url:d['urls'].add(tail)
        bare[scope,b[0]].add(tail[0])
        if len(tail)>=2:direct[scope,tail[0],b[0]].add(tail[1])
    # Same-store family alias: unique preceding owner and >=2 shared
    # immediate continuation tokens in bare and owner-prefixed forms.
    # This is a hypothesis, not a proof of commercial hierarchy.
    owners=defaultdict(dict)
    for (scope,fam,b),ctx in direct.items():
        if fam!=b:owners[scope,fam][b]=ctx
    aliases={}
    for (scope,fam),opts in owners.items():
        if len(opts)!=1:continue
        owner,ctx=next(iter(opts.items()))
        aligned=ctx&bare.get((scope,fam),set())
        if len(aligned)>=2 and len(data[scope,(owner,)]['contexts'])>=2:
            aliases[scope,fam]=(owner,len(aligned))
    frozen_data=MappingProxyType({k:MappingProxyType({x:frozenset(y) for x,y in d.items()}) for k,d in data.items()})
    aliases=MappingProxyType(aliases)
    # Substitution is based on distinct contexts, not duplicated offers.
    viable=defaultdict(set)
    for (scope,b),d in frozen_data.items():
        if len(d['clean'])>=2:
            for p in d['prefixes']:viable[scope,p].add(b)
    viable=MappingProxyType({k:frozenset(v) for k,v in viable.items()})
    out={k:[] for k in ('slot_candidate','distinct_context','branch_diversity','context_url_optional','context_rare_url','context_rare_family','context_no_family')}
    details=[]
    for (r,f),o,(scope,p,b,tail,url,removed) in zip(adapted,existing,staged):
        fam=aliases.get((scope,b[0])) if b else None
        d=frozen_data.get((scope,b),{})
        sub=len(viable.get((scope,p),()))>=2
        stable=len(d.get('clean',()))>=2
        diversified=len(d.get('next',()))>=2
        # Detect a contrary learned slot head in URL only if the target
        # head is absent and exactly one viable competitor is present.
        other={x for x in viable.get((scope,p),()) if x!=b and len(find(slug(r),x))==1}
        contrary=bool(b and not url and len(other)==1 and (not fam or (fam[0],) not in other))
        valid=bool(b and not f['brand'][1] and o['brand_status']!='BRAND_CONFLICT' and not contrary)
        if b and (scope, p + b) in risks:
            valid = False
        base=' '.join(b) if b else None
        inferred=fam[0] if fam else base
        conditions={'slot_candidate':valid,'distinct_context':valid and sub and stable,'branch_diversity':valid and sub and diversified,'context_url_optional':valid and sub and stable and (diversified or url),'context_rare_url':valid and sub and ((stable and (diversified or url)) or url),'context_rare_family':valid and sub and (stable and (diversified or url) or url or bool(fam)),'context_no_family':valid and sub and (stable and (diversified or url) or url)}
        for k in out:
            val=base if k=='context_no_family' else inferred
            out[k].append(o['brand'] or (val if conditions[k] else None))
        details.append({'slot':base,'candidate':inferred,'prefix':p,'contexts':len(d.get('clean',())),'branches':len(d.get('next',())),'substitutions':len(viable.get((scope,p),())),'url_literal':url,'contrary_url':contrary,'family_support':fam[1] if fam else 0,'spec_tokens_removed':removed})
    return out,details


def nested_role_variants(ctx,base=None):
    out,details=base if base is not None else cold_start(ctx)
    tok,key=ctx.tok,ctx.key
    groups=defaultdict(set)
    nested=defaultdict(set)
    field_obs=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    for (r,f),d in zip(ctx.adapted,details):
        scope=(r['category'],r['store']);t=tok(r['title'])
        h,pre=d['slot'],d['prefix']
        if not h or pre is None or f['brand'][1]:continue
        groups[scope,h].add(t)
        if len(t)>len(pre)+2:
            nested[scope,t[len(pre)+1],h].add(t[len(pre)+2:])
        for k,v in r['attrs'].items():
            if key(k) in KEYS['brand']|KEYS['model'] or not isinstance(v,str):continue
            val=tok(v)
            if val:field_obs[scope,h][key(k)][val].add(t)
    roles=defaultdict(set)
    for (scope,h,owner),contexts in nested.items():
        if h!=owner and (scope,h) in groups and len(contexts)>=2:
            roles[scope,h].add(owner)
    frozen_roles=MappingProxyType({k:frozenset(v) for k,v in roles.items()})
    affinity={}
    for (scope,h),owners in frozen_roles.items():
        if len(owners)!=1 or len(groups[scope,h])<2:continue
        owner=next(iter(owners))
        if len(groups[scope,owner])<2 or (scope,owner) in frozen_roles:continue
        fields=[]
        for k,vals in field_obs[scope,h].items():
            ov=field_obs[scope,owner].get(k,{})
            shared={v for v in vals.keys()&ov.keys() if not any(v in fs.get(k,{}) for (s,b),fs in field_obs.items() if s==scope and b not in (h,owner))}
            if shared and len(set().union(*(vals[v] for v in shared)))>=2 and len(set().union(*(ov[v] for v in shared)))>=2:
                fields.append(k)
        if len(fields)>=2:affinity[scope,h]=(owner,tuple(sorted(fields)))
    affinity=MappingProxyType(affinity)
    result={k:[] for k in ('slot_ambiguity_guard','slot_affinity_alias','context_affinity_alias','rare_affinity_alias')}
    traces=[]
    for i,((r,f),d) in enumerate(zip(ctx.adapted,details)):
        scope=(r['category'],r['store']);h=d['slot']
        conflict=(scope,h) in frozen_roles
        a=affinity.get((scope,h))
        explicit=bool(f['brand'][0] and not f['brand'][1] and out['slot_candidate'][i])
        for k,base_key in [('slot_ambiguity_guard','slot_candidate'),('slot_affinity_alias','slot_candidate'),('context_affinity_alias','distinct_context'),('rare_affinity_alias','context_rare_family')]:
            b=out[base_key][i]
            if conflict and not explicit:
                if k!='slot_ambiguity_guard' and a and b: b=a[0]
                else:b=None
            result[k].append(b)
        traces.append({'nested_owner_count':len(frozen_roles.get((scope,h),())),'affinity_field_count':len(a[1]) if a else 0,'affinity_owner':a[0] if a else None})
    return {**out,**result},details,traces

