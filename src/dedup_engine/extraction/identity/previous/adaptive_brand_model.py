"""Experimental brand/model extraction; never authorizes a merge."""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import re
import unicodedata

TOKEN = re.compile(r'[^\W_]+', re.UNICODE)
BRAND_KEYS = {'brand'}  # canonical input field
MODEL_KEYS = {'model'}  # canonical input field


def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', str(s).casefold()) if not unicodedata.combining(c))


def tok(s):
    return tuple(TOKEN.findall(norm(s)))


def shape(part):
    return tuple(re.sub(r'\d+', '#', w) if any(c.isalpha() for c in w) else w for w in part)

def find(seq, part):
    if not part:
        return []
    return [i for i in range(len(seq)-len(part)+1) if seq[i:i+len(part)] == part]


def value(attrs, keys):
    for k, v in attrs.items():
        if norm(k) in keys and isinstance(v, str) and v.strip():
            return v
    return None


def label(row):
    return tok(value(row['attrs'], MODEL_KEYS) or '')


@dataclass
class Result:
    brand: str | None = None
    model: str | None = None
    status: str = 'MODEL_UNKNOWN'
    brand_source: str = 'none'
    candidate: str | None = None
    removed_prefix: str = ''
    removed_suffix: str = ''
    stop_reason: str = ''
    known_anchor: str | None = None
    evidence: str = ''


class AdaptiveExtractor:
    def __init__(self, rows, context_rows=()):
        self.brands = set()
        self.generic = {()}
        self.models = defaultdict(set)
        self.family_brands = defaultdict(set)
        self.families = defaultdict(set)
        self.protected = defaultdict(set)
        self.suffixes = defaultdict(set)
        self.boundaries = defaultdict(set)
        self.boundary_patterns = defaultdict(set)
        self.model_patterns = set()
        self.numeric_only = set()
        self.alpha_families = set()
        samples = []
        prefix_brands = defaultdict(set)
        for r in rows:
            m = label(r)
            t = tok(r['title'])
            hits = find(t, m)
            if len(hits) != 1 or not hits[0]:
                continue
            pre = t[:hits[0]]
            explicit = tok(value(r['attrs'], BRAND_KEYS) or '')
            guessed = explicit or pre[-1:]
            samples.append((r, m, pre, explicit))
            for j in range(1, len(pre)):
                prefix_brands[pre[:j]].add(guessed)
        self.generic.update(p for p,b in prefix_brands.items() if len(b)>=2)
        brand_support = defaultdict(set)
        anchors = []
        for r,m,pre,explicit in samples:
            g = max((p for p in self.generic if pre[:len(p)] == p), key=len, default=())
            b = explicit or pre[len(g):]
            if not b:
                continue
            brand_support[b].add((tok(r['title']),m))
            anchors.append((r,m,b))
            if explicit:
                self.brands.add(explicit)
        self.brands.update(b for b,s in brand_support.items() if len(s)>=2)
        for r,m,b in anchors:
            if b not in self.brands:
                continue
            self.models[b].add(m)
            self.protected[b].update(m)
        # Model family is a non-numeric opening token backed by >=2 distinct models.
        fam_models = defaultdict(set)
        for b,models in self.models.items():
            for m in models:
                if len(m)>1 and m[0].isalpha():
                    fam_models[b,m[0]].add(m)
                if len(m)==1 and m[0].isdigit():
                    self.numeric_only.add(b)
                # Suffixes after identifier are learned, not predefined.
                idpos = next((i for i,x in enumerate(m) if any(c.isdigit() for c in x)), None)
                if idpos is not None:
                    self.suffixes[b].update(m[idpos+1:])
        for (b,f),ms in fam_models.items():
            if len(ms)>=2:
                self.family_brands[f].add(b)
                self.families[b].add(f)
            if any(all(x.isalpha() for x in m) for m in ms):
                self.alpha_families.add((b,f))
        # Only label-free title prefixes with support across brands are learned here.
        contextual_prefixes = defaultdict(set)
        for r in [*rows,*context_rows]:
            t = tok(r['title'])
            for b in self.brands:
                hits=find(t,b)
                if len(hits)==1:
                    contextual_prefixes[t[:hits[0]]].add(b)
        self.generic.update(p for p,bs in contextual_prefixes.items() if len(bs)>=2 and not any(c.isdigit() for x in p for c in x))
        # Learn only from title spans with a unique explicit model anchor.
        # Attribute names and values of specific product features are not preselected.
        for _,m,_ in anchors:
            for i in range(len(m)):
                for n in range(1,min(3,len(m)-i)+1):
                    self.model_patterns.add(shape(m[i:i+n]))
        for r,m,b in anchors:
            t=tok(r['title']); hits=find(t,m)
            if len(hits)!=1: continue
            tail=t[hits[0]+len(m):]
            for i in range(len(tail)):
                for n in range(1,min(3,len(tail)-i)+1):
                    part=tail[i:i+n]; support=(b,m)
                    self.boundaries[part].add(support)
                    pattern=shape(part)
                    if pattern!=part and any(any(c.isalpha() for c in w) for w in part):
                        self.boundary_patterns[pattern].add(support)
        self.learned_specs={p for p,ms in self.boundaries.items() if len(ms)>=2}
        self.learned_patterns={p for p,ms in self.boundary_patterns.items() if len(ms)>=2 and p not in self.model_patterns}
        self.brands_sorted=sorted(self.brands,key=lambda b:(-len(b),b))

    def locate_brand(self, t, attrs):
        explicit=tok(value(attrs, BRAND_KEYS) or '')
        if explicit:
            hits=find(t,explicit)
            return explicit, (hits[0]+len(explicit) if len(hits)==1 else 0), 'attribute'
        hits=[]
        for b in self.brands_sorted:
            for i in find(t,b):
                if t[:i] in self.generic:
                    hits.append((b,i+len(b)))
        if len(set(hits))==1:
            b,i=hits[0]
            return b,i,'learned_brand'
        if hits:
            return None,0,'ambiguous_brand'
        hits=[]
        for i,f in enumerate(t):
            bs=self.family_brands.get(f,set())
            if t[:i] in self.generic and len(bs)==1:
                hits.append((next(iter(bs)),i))
        if len(set(hits))==1:
            b,i=hits[0]
            return b,i,'learned_family'
        return None,0,'no_brand'

    def boundary(self, text, spans, t, i, b, attrs):
        snapshot = getattr(self, 'specification_snapshot', None)
        if snapshot is not None:
            decision = snapshot.boundary(t, i, b, attrs, self)
            if decision:
                return decision
        # A suffix pattern is evidence, not a globally forbidden token.
        # A token observed within model identities is ambiguous at a new boundary.
        for n in range(min(3,len(t)-i),0,-1):
            part=t[i:i+n]
            if part not in self.learned_specs and shape(part) not in self.learned_patterns:
                continue
            if t[i] in self.protected.get(b, ()) or shape(part) in self.model_patterns:
                # Exact model protection takes precedence; do not cut a possibly valid extension.
                return 'ambiguous_learned_boundary'
            return 'learned_suffix_span'
        return None

    def extract(self, row, baseline=False, preserve=True, resolved_brand=None):
        text=norm(row['title'])
        spans=list(TOKEN.finditer(text))
        t=tuple(x.group() for x in spans)
        attrs=row['attrs']
        b,start,source=resolved_brand if resolved_brand is not None else self.locate_brand(t,attrs)
        orig=label(row)
        r=Result(brand=' '.join(b) if b else None,brand_source=source)
        if preserve and orig:
            r.model=' '.join(orig);r.status='MODEL_ATTRIBUTE';r.stop_reason='original_attribute_preserved'
            if not b:r.evidence='no_commercial_key_without_brand'
            return r
        if not b:
            r.status='NO_BRAND';r.stop_reason=source;return r
        # Skip known leading category phrases after an explicit brand if present.
        if source=='attribute' and start==0:
            g=max((p for p in self.generic if t[:len(p)]==p),key=len,default=())
            start=len(g)
        r.removed_prefix=' '.join(t[:start])
        rest=t[start:]
        anchors=sorted((m for m in self.models.get(b, ()) if rest[:len(m)]==m),key=lambda x:(-len(x),x))
        anchor=anchors[0] if anchors else ()
        r.known_anchor=' '.join(anchor) or None
        if baseline:
            if anchor:
                r.model=' '.join(anchor);r.status='MODEL_KNOWN';r.stop_reason='longest_known_anchor'
            else:r.stop_reason='no_known_anchor'
            return r
        # Protected exact anchor is established before any specification cut.
        end=len(t);reason='end_of_title'
        for i in range(start+len(anchor),len(t)):
            why=self.boundary(text,spans,t,i,b,attrs)
            if why:
                end=i;reason=why;break
        candidate=t[start:end]
        r.removed_suffix=' '.join(t[end:]);r.stop_reason=reason
        if not candidate:
            r.status='SPECIFICATION_ONLY' if end<len(t) else 'MODEL_UNKNOWN'
            return r
        r.candidate=' '.join(candidate)
        if reason=='ambiguous_learned_boundary':
            r.status='MODEL_CANDIDATE_REVIEW'
            r.candidate=' '.join(t[start:])
            r.removed_suffix=''
            r.evidence='learned_suffix_overlaps_model_evidence'
            return r
        if anchor and candidate==anchor:
            r.model=r.candidate;r.status='MODEL_KNOWN';r.evidence='exact_anchor_protected';return r
        if reason=='end_of_title' and not (anchor and candidate==anchor):
            r.status='MODEL_CANDIDATE_REVIEW';r.evidence='unverified_end_boundary';return r
        if anchor:
            extra=candidate[len(anchor):]
            if all(x in self.suffixes.get(b, ()) or any(c.isdigit() for c in x) for x in extra):
                r.model=r.candidate;r.status='MODEL_EXTENDED';r.evidence='known_anchor_plus_learned_suffix_or_identifier'
            else:
                r.status='MODEL_CANDIDATE_REVIEW';r.evidence='unverified_continuation_after_known_anchor'
            return r
        has_id=any(any(c.isdigit() for c in x) for x in candidate)
        family=candidate[0] in self.families.get(b, ())
        if len(candidate)==1 and candidate[0].isdigit() and b not in self.numeric_only:
            r.status='MODEL_CANDIDATE_REVIEW';r.evidence='ambiguous_bare_number';return r
        if has_id:
            # Unknown words after the identifier may be an unlearned specification or suffix.
            last_id=max(i for i,x in enumerate(candidate) if any(c.isdigit() for c in x))
            tail=candidate[last_id+1:]
            if tail and not all(x in self.suffixes.get(b, ()) or x in self.protected.get(b, ()) for x in tail):
                r.status='MODEL_CANDIDATE_REVIEW';r.evidence='unverified_tail';return r
            r.model=r.candidate;r.status='MODEL_DISCOVERED';r.evidence='brand_plus_identifier'
            return r
        if family and len(candidate)>1 and (b,candidate[0]) in self.alpha_families:
            r.status='MODEL_CANDIDATE_REVIEW';r.evidence='alphabetic_model_family';return r
        r.status='MODEL_CANDIDATE_REVIEW';r.evidence='no_verified_model_structure';return r
