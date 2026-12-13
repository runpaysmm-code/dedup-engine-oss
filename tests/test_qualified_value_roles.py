import unittest
from types import SimpleNamespace
from dedup_engine.learning.qualified_value_roles import qualified_value, WithheldExpression

D,G=(1,"detail"),(1,"general")
F=("family",)
def fixture(rows):
    state={"accepted":{"black":("black",2,2),"blue":("blue",2,2),"gray":("gray",2,2)},
           "targets":("black","blue","gray"),"root":lambda x:x}
    return SimpleNamespace(learn=lambda *args: dict(state,rows=rows),
                           semantic=lambda f,q,t:(q,1.,1.) if q in t else (None,0.,0.))

def infer(rows, text="metal black", specific=None):
    return qualified_value(fixture(rows),D,G,text,F,
                           {"specific":specific or text,"global_value":"black","status":"learned_token"})

class QualifiedRolesTests(unittest.TestCase):
    def test_local_role_distinct_expressions_not_class_vote(self):
        rows={(F,"metal gray","gray"),(F,"metal blue","blue")}
        self.assertEqual(infer(rows),"black")
        self.assertEqual(infer(rows,"metalblack","metal black"),"black")
        self.assertIsNone(infer({(F,"metal gray","gray")}))
        self.assertIsNone(infer(rows|{(F,"metal black","blue")}))

    def test_independent_roles_and_no_unknown_modifier(self):
        rows={(("a",),"metal gray","gray"),(("b",),"metal blue","blue")}
        self.assertEqual(infer(rows),"black")
        self.assertIsNone(infer(rows,"unknown black"))
        self.assertIsNone(infer(rows,"metal extra black"))
        self.assertIsNone(infer(rows,"black metal"))
        self.assertIsNone(infer(rows,"metal black case"))
        self.assertIsNone(infer(rows,"not metal black"))
        self.assertIsNone(infer(rows,"metal blue black"))
        self.assertIsNone(infer(rows,"other black","metal black"))

    def test_exact_expression_does_not_train_own_role(self):
        rows={(("a",),"metal black","black"),(("b",),"metal black","black")}
        self.assertIsNone(infer(rows))


    def test_holdout_hides_target_expression_only(self):
        rows={(F,"metal black","blue"),(F,"metal gray","gray"),(("a",),"metal black","black")}
        h=fixture(rows)
        h.min_families=2
        w=WithheldExpression(h,D,G,F,"metal black")
        self.assertEqual(w.learn(D,G)["rows"],rows-{(F,"metal black","blue")})
        self.assertEqual(h.learn(D,G)["rows"],rows)


    def test_role_witness_may_use_semantic_class_not_learned_token(self):
        h=fixture({(F,"metal gray","gray"),(F,"metal blue","blue")})
        old=h.learn
        def learn(*args):
            st=old(*args)
            return dict(st,accepted={k:v for k,v in st["accepted"].items() if k!="gray"})
        h.learn=learn
        self.assertEqual(qualified_value(h,D,G,"metal black",F,
                         {"specific":"metal black","global_value":"black","status":"learned_token"}),"black")

    def test_one_edit_requires_both_semantic_views_and_class_margin(self):
        rows={(("a",),"frost black","black"),(("b",),"plain blue","blue")}
        h=fixture(rows)
        h.threshold=.84
        h.margin=.04
        def rank(f,q,targets):
            return sorted([(.96 if v in ("frost black","frost") else .7,v,q) for v in targets],reverse=True)
        h.rank=rank
        args=(h,D,G,"frosty black",F,{"specific":"frosty black","global_value":"black","status":"learned_token"})
        self.assertEqual(qualified_value(*args),"black")
        h.rank=lambda f,q,ts:[(.7,v,q) for v in ts]
        self.assertIsNone(qualified_value(*args))
        h.rank=rank
        self.assertIsNone(qualified_value(h,D,G,"frosty black case",F,{"global_value":"black","status":"learned_token"}))
        conflict=fixture(rows|{(("c",),"frost black","blue")})
        conflict.rank=rank
        conflict.threshold=.84
        conflict.margin=.04
        self.assertIsNone(qualified_value(conflict,*args[1:]))
