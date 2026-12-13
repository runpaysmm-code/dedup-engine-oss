"""T23.4 guarded adaptive Brand cascade, diagnostic only."""
from dedup_engine.extraction.identity.cascade_context import CascadeContext
from dedup_engine.extraction.identity.token_role import token_role
from dedup_engine.extraction.identity.cold_start import nested_role_variants

def optional_url_shadow(ctx):
 oo=ctx.observations
 out={k:[] for k in ('all_candidates','agreement_optional_url','agreement_or_weak_url','agreement_structural_or_anchor')}
 for (row,f),o in zip(ctx.adapted,oo):
  b=o['brand_candidate'];e=o['candidate_evidence']
  valid=bool(b and o['brand_status']=='BRAND_CANDIDATE' and row['category'] is not None and row['store'] is not None and not f['brand'][1] and o['brand_representation']!='representation_disagreement')
  agreement=valid and e['resolution']=='agreement'
  weak=valid and e['resolution']=='weak_agreement' and e['url_literal_agreement'] and o['brand_representation']=='weak_slot_representation_corroborated'
  structural=o['structural_slot_reason'] in ('cross_store_slot_candidate','structural_family_candidate')
  support=bool(structural or e['adjacent_original_model'] or e['supporting_other_models']>=2)
  flags={'all_candidates':valid,'agreement_optional_url':agreement,'agreement_or_weak_url':agreement or weak,'agreement_structural_or_anchor':agreement and support}
  for k in out:out[k].append(o['brand'] or (b if flags[k] else None))
 return out,oo


def cascade_policies(ctx):
    optional,oo=optional_url_shadow(ctx)
    role,rd=token_role(ctx)
    cold,cd,ct=nested_role_variants(ctx)
    tok=ctx.tok
    names=('strict','agreement','agreement_rare','cascade_broad','cascade_context','cascade_guarded','cascade_guarded_no_rare')
    out={k:[] for k in names}
    paths={k:[] for k in names}
    trace=[]
    for i,((r,f),o) in enumerate(zip(ctx.adapted,oo)):
        e=o['candidate_evidence']
        explicit=o['brand']
        agree=optional['agreement_optional_url'][i]
        rare=optional['agreement_or_weak_url'][i] if not agree else None
        rl=role[i]
        c=cold['slot_affinity_alias'][i]
        cx=cold['context_affinity_alias'][i]
        ctrace=ct[i]; d=cd[i]
        # Only meaningful candidates count as a competing interpretation.
        # A bare head in an identified family is not an independent vote.
        strong_t19=e['selected_candidate'] if e['resolution'] in ('agreement','recovered','baseline') else None
        # Distinguish a conflicting proposal from a merely missing proposal.
        blocked=bool(f['brand'][1] or o['brand_status']=='BRAND_CONFLICT' or o['brand_representation']=='representation_disagreement' or e['resolution'] in ('ambiguous','blocked_conflict'))
        role_conflict=bool(strong_t19 and rl and tok(strong_t19)!=tok(rl))
        cold_conflict=bool(strong_t19 and c and tok(strong_t19)!=tok(c))
        # Cold-start needs a diverse learned slot and either repeated
        # contexts or the same literal head in title and URL for a rare case.
        # Affinity-based aliases remain distinct from direct literals.
        cold_supported=bool(c and d['substitutions']>=2 and (d['contexts']>=2 or d['url_literal'] or ctrace['affinity_field_count']>=2))
        # If a stronger detector has an interpretation, fallback must
        # agree with it. A weaker detector cannot veto a valid explicit
        # Brand or the primary method by itself.
        role_allowed=bool(rl and not role_conflict and (not c or tok(c)==tok(rl) or not cold_supported))
        cold_allowed=bool(cold_supported and not cold_conflict and (not rl or tok(rl)==tok(c)))
        # Guarded role fallback uses explicit Model adjacency OR stable
        # varied continuation + substitution; no Model requirement.
        role_guard=bool(role_allowed and rd[i]['substitution'] and (rd[i]['anchored'] or rd[i]['stable']) and not rd[i]['model_overlap'])
        # Rare fallback accepts the already tested weak agreement only
        # if no other eligible candidate contradicts it.
        rare_allowed=bool(rare and (not rl or tok(rl)==tok(rare)) and (not c or not cold_supported or tok(c)==tok(rare)))
        # No current output is automatically a public confirmed Brand.
        for k in names:
            options=[('existing',explicit)]
            if k!='strict':options.append(('agreement',agree))
            if k=='agreement_rare':options.append(('rare',rare))
            if k=='cascade_broad':options.extend([('token_role',rl),('rare',rare),('cold_start',c)])
            if k=='cascade_context':options.extend([('token_role',rl),('rare',rare),('cold_context',cx)])
            if k=='cascade_guarded':options.extend([('token_role',rl if role_guard else None),('rare',rare if rare_allowed else None),('cold_start',c if cold_allowed else None)])
            if k=='cascade_guarded_no_rare':options.extend([('token_role',rl if role_guard else None),('cold_context',cx if cold_allowed else None)])
            stage,val='abstain',None
            for path,b in options:
                if not b:continue
                if path!='existing' and blocked:continue
                stage,val=path,b
                break
            out[k].append(val);paths[k].append(stage)
        trace.append({'blocked':blocked,'role_conflict':role_conflict,'cold_conflict':cold_conflict,'cold_supported':cold_supported,'rare_allowed':rare_allowed,'role_guard':role_guard})
    return out,paths,oo,trace

# Fixed variants before evaluation, independent of store names and truth labels.


def evaluate_cascade(adapted, observations, *, cache_enabled=True, prefix_validation=True):
    """Return final per-offer review decisions, not learned dictionaries."""
    ctx = CascadeContext(adapted, observations, cache_enabled=cache_enabled,
                         prefix_validation=prefix_validation)
    try:
        values, paths, _, trace = cascade_policies(ctx)
        return tuple({"brand_candidate": value, "path": path, **flags}
                     for value, path, flags in zip(values["cascade_guarded"],
                                                  paths["cascade_guarded"], trace, strict=True))
    finally:
        ctx.close()


def aligned_model_candidate(row, fields, observation, brand):
    """Reuse the validated model path only if its Brand interpretation agrees."""
    from dedup_engine.extraction.identity.previous.adaptive_brand_model import tok, find
    if not brand or fields["brand"][1] or fields["model"][1]:
        return None, "identity_unresolved"
    if observation["brand_status"] == "BRAND_CONFLICT":
        return None, "brand_conflict"
    if observation.get("model"):
        return observation["model"], "existing_model"
    previous = observation.get("brand") or observation.get("brand_candidate")
    proposed = observation.get("model_candidate")
    title, bt = tok(row["title"]), tok(brand)
    if proposed and previous and tok(previous) == bt and len(find(title,tok(proposed))) == 1:
        return proposed, "existing_aligned_model_candidate"
    original = fields["model"][0]
    if original:
        mh,bh = find(title,tok(original)),find(title,bt)
        if len(mh)==len(bh)==1 and bh[0]+len(bt)<=mh[0] and tok(original)!=bt:
            return original,"literal_brand_and_original_model"
    return None,"no_aligned_model_evidence"
