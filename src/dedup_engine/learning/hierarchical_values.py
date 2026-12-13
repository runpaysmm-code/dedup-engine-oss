"""T9.1: evidence-based hierarchical facet projection, independent of matching."""
from collections import defaultdict, Counter
import re
import unicodedata
from dedup_engine.config.global_config import NEGATIONS, FALSE_VALUES

def tokens(value):
    return tuple(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",value).casefold()))

def text_only(value):
    return bool(tokens(value)) and all(t.isalpha() for t in tokens(value)) and all(c.isalpha() or c.isspace() or c=="-" for c in value)

POLARITY_TOKENS = frozenset(t for v in NEGATIONS | FALSE_VALUES | {"not"} for t in tokens(v))


def safe_text(value):
    if not isinstance(value, str) or not text_only(value):
        return False
    return not (set(tokens(value)) & POLARITY_TOKENS)


def contains(hay, needle):
    return bool(needle) and any(hay[i:i+len(needle)]==needle for i in range(len(hay)-len(needle)+1))

def word_splits(word):
    """Use the same minimum component size in resolution and validation."""
    for pos in range(3, len(word) - 2):
        yield word[:pos], word[pos:]


def clean_tail(fragment,title,units):
    ts=tokens(re.sub(r"(\d)([^\W\d_])",r"\1 \2",title)); parts=tokens(fragment)
    if len(parts)>1 and parts[0] in units:
        matches=[i for i in range(1,len(ts)-len(parts)+1) if ts[i:i+len(parts)]==parts and ts[i-1].isdigit()]
        if len(matches)==1:return " ".join(parts[1:])
    return fragment

def learn_units(raw):
    # A token must belong to a predominantly scalar-numeric attribute, not a model identifier.
    totals=Counter(); numeric=Counter(); observed=defaultdict(set)
    for p,attrs in raw.items():
        for f,values in attrs.items():
            for v in values:
                totals[f]+=1
                m=re.fullmatch(r"\d+(?:[.,]\d+)?\s+([^\W\d_]+)",v)
                if m:
                    numeric[f]+=1
                    observed[f,m[1]].add(p)
    return {u for (f,u),ps in observed.items() if len(ps)>=2 and numeric[f]/totals[f]>=.9}


class Hierarchy:
    def __init__(self, raw, signatures, relations, rank, threshold=.84, margin=.04, min_families=2, min_expressions=2):
        self.rank=rank;self.threshold=threshold;self.margin=margin
        self.min_families=min_families;self.min_expressions=min_expressions
        self._semantic_cache={}
        self._learn_cache={}
        self.rows=defaultdict(set)
        self.relations=frozenset(relations)
        for p,attrs in raw.items():
            s=signatures.get(p,{})
            if not s.get("known") or not s.get("anchor") or s.get("boundary_provisional"):continue
            fam=tuple(s["anchor"])
            for d,g in self.relations:
                dv=attrs.get(d,set());gv=attrs.get(g,set())
                if len(dv)!=1 or len(gv)!=1:continue
                x=next(iter(dv));y=next(iter(gv))
                if safe_text(x) and safe_text(y):self.rows[d,g].add((fam,x,y))
        self.rows={k:frozenset(v) for k,v in self.rows.items()}

    def semantic(self,g,q,targets):
        key=(g,q,tuple(targets))
        if key not in self._semantic_cache:
            self._semantic_cache[key]=self._semantic(g,q,key[2])
        return self._semantic_cache[key]

    def _semantic(self,g,q,targets):
        if q in targets:return q,1.,1.
        ranked=self.rank(g,q,targets)
        if not ranked:return None,0.,0.
        score,v,*_=ranked[0]; gap=score-ranked[1][0] if len(ranked)>1 else 0.
        return (v if score>=self.threshold and gap>=self.margin else None),float(score),float(gap)

    def learn(self,d,g,excluded=None):
        key=(d,g,excluded)
        if key not in self._learn_cache:
            self._learn_cache[key]=self._learn(d,g,excluded)
        return self._learn_cache[key]

    def _learn(self,d,g,excluded=None):
        rows={z for z in self.rows.get((d,g),()) if z[0]!=excluded}
        values=tuple(sorted({y for _,x,y in rows}))
        by_detail=defaultdict(lambda:defaultdict(set))
        for fam,x,y in rows:by_detail[x][y].add(fam)
        roots={}
        # Root projection: require shared specific values recorded under both general labels.
        for child in values:
            choices=[]
            for parent in values:
                if parent==child or len(tokens(parent))>=len(tokens(child)) or not contains(tokens(child),tokens(parent)):continue
                examples={x for x,by in by_detail.items() if child in by and parent in by}
                families={fam for x in examples for y in (child,parent) for fam in by_detail[x][y]}
                if len(examples)<self.min_expressions or len(families)<self.min_families+1:continue
                ranked=self.rank(g,child,(parent,))
                if not ranked:continue
                sem=ranked[0][0]
                if sem>=self.threshold:choices.append((parent,examples,families,float(sem)))
            if len(choices)==1:roots[child]=choices[0]
        def root(v):
            visited=set()
            while v in roots and v not in visited:
                visited.add(v);v=roots[v][0]
            return v
        targets=tuple(sorted({root(v) for v in values}))
        token_vocab={t for _,x,y in rows for t in tokens(x)}
        token_rank={t:self.semantic(g,t,targets) for t in sorted(token_vocab)}
        support=defaultdict(set);contradictions=defaultdict(set);mixed=[]
        for fam,x,y in sorted(rows):
            y=root(y)
            ts=set(tokens(x))
            candidates={token_rank[t][0] for t in ts if token_rank[t][0]}
            # Mixed-color/finish expressions are retained but not used to teach a single token.
            if len(candidates)>1:
                mixed.append((fam,x,y,sorted(candidates)));continue
            for t in ts:
                proposed=token_rank[t][0]
                if proposed is None:continue
                (support if proposed==y else contradictions)[t].add((fam,x,y))
        accepted={}
        for t,obs in support.items():
            if contradictions[t]:continue
            if len({fam for fam,x,y in obs})>=self.min_families and len({x for fam,x,y in obs})>=self.min_expressions:
                accepted[t]=(token_rank[t][0],len({fam for fam,x,y in obs}),len({x for fam,x,y in obs}))
        return dict(rows=rows,roots=roots,targets=targets,token_rank=token_rank,accepted=accepted,mixed=mixed,contradictions=dict(contradictions),vocab=token_vocab,root=root)
    def resolve(self,d,g,value,excluded=None):
        if (d,g) not in self.relations:return dict(status="no_hierarchy",specific=value,global_value=None)
        if not safe_text(value):return dict(status="protected_structure",specific=value,global_value=None)
        state=self.learn(d,g,excluded)
        parts=tokens(value)
        options=[]
        for i,t in enumerate(parts):
            for a, b in word_splits(t):
                if a in state["accepted"] or b in state["accepted"]:
                    options.append(parts[:i]+(a,b)+parts[i+1:])
        # Prefer one segmentation with both components seen; otherwise abstain if ambiguous.
        complete=[x for x in options if all(t in state["vocab"] for t in x)]
        options=sorted(set(complete or options))
        specific=" ".join(options[0]) if len(options)==1 else value
        if len(options)>1:return dict(status="ambiguous_segmentation",specific=value,global_value=None)
        exact={state["root"](y) for fam,x,y in state["rows"] if x==value or x==specific}
        if len(exact)>1:return dict(status="contradictory_detail",specific=specific,global_value=None)
        matched={t:state["accepted"][t] for t in tokens(specific) if t in state["accepted"]}
        candidates={v[0] for v in matched.values()}
        # A second plausible base token, even without sufficient independent evidence, blocks inference.
        plausible={self.semantic(g,t,state["targets"])[0] for t in tokens(specific)}-{None}
        if len(exact)==1:
            target=next(iter(exact))
            families={fam for fam,x,y in state["rows"] if x in (value,specific) and state["root"](y)==target}
            semantic=self.semantic(g,specific,state["targets"])[0]
            token_confirmed=candidates=={target} and plausible==candidates
            # One observed family is not enough. Two need independent semantic/token corroboration.
            # Multiple unrelated base tokens may only be resolved by a repeatedly observed full expression.
            if len(families)>=3 or (len(families)>=2 and (semantic==target or token_confirmed)):
                return dict(status="observed_detail",specific=specific,global_value=target,reference_families=len(families))
            if not token_confirmed:
                return dict(status="insufficient_detail_support",specific=specific,global_value=None)
        if len(candidates)==1 and plausible==candidates:
            return dict(status="learned_token",specific=specific,global_value=next(iter(candidates)),evidence=matched)
        return dict(status="ambiguous_tokens" if len(plausible)>1 else "insufficient_evidence",specific=specific,global_value=None)
