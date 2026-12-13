"""T7: cross-product consensus, review only; never overwrite catalog data."""
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from urllib.parse import urlsplit, unquote
from dedup_engine.learning.family_validation import evidence
from dedup_engine.learning.family_boundary import suspect_families

def numeric_listing_evidence(value, product):
    # Only exact, unit-bearing scalar strings. URL and title are not independent stores.
    if len(value)!=1:return []
    m=re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*([a-zA-Z]+)",value[0])
    if not m:return []
    number,unit=m.groups()
    pattern=r"(?<![\w.,])"+re.escape(number)+r"[\s-]*"+re.escape(unit)+r"(?![\w])"
    path=unquote(urlsplit(product.get("url_product","")).path)
    return [k for k,x in (("title",product.get("title","")),("url",path))
            if re.search(pattern,x,re.I)]

def lexical_tokens(text):
    return tuple(re.findall(r"[^\W_]+|[+]",unicodedata.normalize("NFKC",text).casefold()))

def subsequence(short,long):
    it=iter(long)
    return bool(short) and all(any(t==x for t in it) for x in short)

def lexical_hints(support):
    # Advisory only. Containment is not equality (e.g. Pro vs Pro Max).
    hints=[]
    repeated={v for v,by in support.items() if any(len(gs)>=2 for gs in by.values())}
    for short,long in ((a,b) for a,b in combinations(support,2)):
        if len(short)!=1 or len(long)!=1:continue
        a,b=lexical_tokens(short[0]),lexical_tokens(long[0])
        if len(a)>len(b):short,long=long,short;a,b=b,a
        if len(a)<3 or len(a)==len(b) or not subsequence(a,b):continue
        if short in repeated and long in repeated and len(set(support[short])|set(support[long]))>=2:
            alternatives=[v for v in support if v not in (short,long) and len(v)==1 and subsequence(a,lexical_tokens(v[0]))]
            hints.append(dict(short=short,long=long,other_extensions=alternatives))
    return hints

def inspect_row(row, group_of, products, adaptive, suspect=False):
    sv,gv,support,_=evidence(row["stores"],group_of)
    conflicts={g for g,vs in gv.items() if len(vs)>1}
    results=[]
    for g,values in gv.items():
        isolated={v for v in values if len(support[v])==1 and
                  len(set().union(*support[v].values()))==1}
        if g not in conflicts and not isolated:continue
        # Only inspect isolated values if family contains a competing value.
        if len(support)<2:continue
        listing={}
        for store,info in row["stores"].items():
            for v,ids in info["values"].items():
                if v not in isolated:continue
                for p in ids:
                    if group_of[p]==g and (ev:=numeric_listing_evidence(v,products[p])):
                        listing[p]=ev
        candidate=None
        if suspect:status="family_scope_review"
        elif adaptive["classification"] in ("supported_variation","probable_variation"):
            status="preserve_variation"
        elif g not in conflicts:
            status="rare_listing_supported" if listing else "rare_value_review"
        else:
            # Hold out the whole target canonical group and all other conflicted groups.
            _,_,train,_=evidence(row["stores"],group_of,conflicts|{g})
            eligible=[]
            for v in values:
                by=train.get(v,{})
                if sum(len(gs)>=2 for gs in by.values())<2:continue
                if len(set().union(*by.values()))<3:continue
                if any(other!=v for other in train):continue
                eligible.append(v)
            if len(eligible)==1:
                candidate=eligible[0];status="consensus_candidate_review"
            else:status="conflict_unresolved"
        results.append(dict(group=g,values=sorted(values),isolated=sorted(isolated),status=status,
                            candidate=candidate,listing_evidence=listing))
    return dict(reviews=results,lexical_hints=[] if suspect else lexical_hints(support),family_scope_review=suspect)

def review_profiles(rows,adaptive,canonical_products,products,signatures,categories,vocabulary):
    group_of={p:min(c["members"]) for c in canonical_products for p in c["members"]}
    suspect=suspect_families(products,signatures,categories,vocabulary)
    out={k:inspect_row(r,group_of,products,adaptive[k],k[0] in suspect) for k,r in rows.items()}
    return dict(rows=out,suspect_families=suspect,
                counts=dict(Counter(z["status"] for v in out.values() for z in v["reviews"])),
                lexical_hint_count=sum(len(v["lexical_hints"]) for v in out.values()))
