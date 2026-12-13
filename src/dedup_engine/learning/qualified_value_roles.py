"""Learn prefix qualifier roles separately from global class labels."""
from dedup_engine.learning.hierarchical_values import safe_text, tokens


def qualified_value(h, d, g, fragment, family, resolved):
    """A novel prefix is not licensed by one known base token alone.

    Class learning remains leave-family-out. Qualifier role evidence can
    come from independently observed complete detail expressions in this
    family, but cannot establish the predicted class. No suffix stripping.
    """
    if not family or not safe_text(fragment):
        return None
    state = h.learn(d,g,family)
    expression = resolved.get("specific") or fragment
    if not safe_text(expression):
        return None
    ts = tokens(expression)
    if len(ts)<2 or "".join(ts)!="".join(tokens(fragment)):
        return None
    value = resolved.get("global_value")
    if not value or resolved.get("status")!="learned_token":
        return None
    accepted = state["accepted"]
    if ts[-1] not in accepted or accepted[ts[-1]][0]!=value:
        return None
    if any(t in accepted for t in ts[:-1]):
        return None
    plausible = {h.semantic(g,t,state["targets"])[0] for t in ts}-{None}
    if plausible!={value}:
        return None
    rows=h.learn(d,g)["rows"]
    # Whole-expression labels can veto but cannot vote for a new class.
    whole={state["root"](y) for _,x,y in rows if tokens(x)==ts}
    if whole and whole!={value}:
        return None
    prefix=ts[:-1]
    witnesses=set()
    for fam,x,y in rows:
        xt=tokens(x)
        if xt==ts or len(xt)<=len(prefix) or xt[:len(prefix)]!=prefix:
            continue
        # Require an independently learned final base in the role examples.
        # The qualifier may shift shade: it is not itself a class label.
        final=accepted.get(xt[-1])
        if safe_text(x) and (final or h.semantic(g,xt[-1],state["targets"])[0]==state["root"](y)):
            witnesses.add((fam,xt,state["root"](y)))
    independent={fam for fam,_,_ in witnesses if fam!=family}
    local={(x,y) for fam,x,y in witnesses if fam==family}
    if len(independent)>=2 or (len({x for x,y in local})>=2 and len({y for x,y in local})>=2):
        return value
    # A one-edit variation in a single prefix token is a hypothesis, not
    # an alias by itself. Require an exact independently known final base,
    # complete observed detail, and semantic agreement of both the prefix
    # and the whole expression. Do not learn a mapping for later jobs.
    if len(ts)!=2 or not hasattr(h,"rank"):
        return None
    aliases=set()
    for fam,x,y in rows:
        xt=tokens(x)
        if (len(xt)==2 and xt[-1]==ts[-1] and xt[0]!=ts[0]
                and _one_edit(ts[0],xt[0]) and state["root"](y)==value):
            aliases.add(xt)
    if len(aliases)!=1:
        return None
    alias=next(iter(aliases))
    phrase=" ".join(ts)
    known=" ".join(alias)
    # Compare the candidate against *all* raw complete detail labels,
    # including competitors whose base is another class.
    vocabulary=tuple(sorted({" ".join(tokens(x)) for _,x,_ in rows if safe_text(x)}))
    labels={state["root"](y) for _,x,y in rows if tokens(x)==alias}
    if labels!={value}:
        return None
    ranked=h.rank(d,phrase,vocabulary)
    if not ranked or ranked[0][1]!=known or ranked[0][0]<h.threshold:
        return None
    # Competing labels with the same class need not lower class confidence.
    competitors={ " ".join(tokens(x)) for _,x,y in rows if state["root"](y)!=value }
    competing=[score for score,x,*_ in ranked if x in competitors]
    if not competing or ranked[0][0]-max(competing)<h.margin:
        return None
    modifier_rank=h.rank(d,ts[0],(alias[0],))
    if not modifier_rank or modifier_rank[0][0]<h.threshold:
        return None
    return value


def _one_edit(a,b):
    if min(len(a),len(b))<3 or abs(len(a)-len(b))>1 or a==b:
        return False
    if len(a)==len(b):
        return sum(x!=y for x,y in zip(a,b))==1
    if len(a)>len(b):
        a,b=b,a
    return any(b[:i]+b[i+1:]==a for i in range(len(b)))


class WithheldExpression:
    """Evaluation adapter: hide the target family's expression labels.

    Other families and other expressions remain available. The base
    hierarchy's leave-family-out class learning is unchanged.
    """
    def __init__(self,hierarchy,d,g,family,text):
        self.h=hierarchy
        self.d,self.g,self.family,self.text=d,g,family,tokens(text)
        self.min_families=hierarchy.min_families
        self.threshold=getattr(hierarchy,"threshold",.84)
        self.margin=getattr(hierarchy,"margin",.04)

    def rank(self,*args):
        return self.h.rank(*args)

    def semantic(self,*args):
        return self.h.semantic(*args)

    def learn(self,d,g,excluded=None):
        state=self.h.learn(d,g,excluded)
        if (d,g)==(self.d,self.g) and excluded is None:
            return dict(state,rows={z for z in state["rows"]
                         if not (z[0]==self.family and tokens(z[1])==self.text)})
        return state
