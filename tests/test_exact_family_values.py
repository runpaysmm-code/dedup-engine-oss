import unittest
from dedup_engine.learning.exact_family_values import ExactFamilyValues

D,G,N=(1,"detail"),(1,"general"),(1,"capacity")

class ExactFamilyValueTests(unittest.TestCase):
    def fixture(self, *, duplicate=False, conflict=False, same_store=False, provisional=False):
        raw={0:{D:{"blue black"},G:{"black"},N:{"128 gb"}},
             1:{D:{"blue black"},G:{"red" if conflict else "black"},N:{"128 gb" if duplicate else "256 gb"}},2:{}}
        sig={i:{"known":True,"anchor":("model",),"raw_confirmed":True} for i in raw}
        sig[1]["boundary_provisional"]=provisional
        groups=[{"canonical_id":i,"members":[i]} for i in raw]
        return ExactFamilyValues(raw,sig,{(D,G)},{i:1 for i in raw},{0:1,1:1,2:1 if same_store else 2},groups)

    def test_whole_expression_only(self):
        x=self.fixture()
        self.assertEqual(x.propose(2,D,G,"blue black",("model",),2),"black")
        for text in ("black","blue black case","not blue black","black blue"):
            self.assertIsNone(x.propose(2,D,G,text,("model",),2))
        self.assertIsNone(x.propose(2,D,G,"blue black",("other",),2))
    def test_duplicate_conflicting_provisional_sources(self):
        for args in ({"duplicate":True},{"conflict":True},{"provisional":True}):
            self.assertIsNone(self.fixture(**args).propose(2,D,G,"blue black",("model",),2))
    def test_no_same_store_or_same_group_support(self):
        self.assertIsNone(self.fixture(same_store=True).propose(2,D,G,"blue black",("model",),1))
        self.assertIsNone(self.fixture().propose(0,D,G,"blue black",("model",),2))


    def test_ambiguous_numeric_observations_in_one_group_do_not_count(self):
        raw={0:{D:{"blue black"},G:{"black"},N:{"128 gb"}},
             1:{D:{"blue black"},G:{"black"},N:{"256 gb"}},
             2:{D:{"blue black"},G:{"black"},N:{"512 gb"}},3:{}}
        sig={i:{"known":True,"anchor":("model",),"raw_confirmed":True} for i in raw}
        groups=[{"canonical_id":0,"members":[0,1]},{"canonical_id":2,"members":[2]},{"canonical_id":3,"members":[3]}]
        snap=ExactFamilyValues(raw,sig,{(D,G)},{i:1 for i in raw},{0:1,1:1,2:1,3:2},groups)
        self.assertIsNone(snap.propose(3,D,G,"blue black",("model",),2))


    def test_single_exact_detail_needs_independent_semantic_class(self):
        from types import SimpleNamespace
        raw={0:{D:{"metal gray"},G:{"gray"},N:{"128 gb"}},1:{}}
        sig={i:{"known":True,"anchor":("model",),"raw_confirmed":True} for i in raw}
        groups=[{"canonical_id":i,"members":[i]} for i in raw]
        snap=ExactFamilyValues(raw,sig,{(D,G)},{i:1 for i in raw},{0:1,1:2},groups)
        rows={(("a",),"dark gray","gray"),(("b",),"light gray","gray")}
        h=SimpleNamespace(min_families=2,learn=lambda *a:{"rows":rows,"targets":("gray","blue"),"root":lambda x:x},
                          semantic=lambda f,t,ts:(t,1,1) if t in ts else (None,0,0))
        self.assertEqual(snap.propose_corroborated(1,D,G,"metal gray",("model",),2,h),"gray")
        self.assertIsNone(snap.propose_corroborated(1,D,G,"gray",("model",),2,h))
        self.assertIsNone(snap.propose_corroborated(1,D,G,"metal gray",("other",),2,h))
        rows.pop()
        self.assertIsNone(snap.propose_corroborated(1,D,G,"metal gray",("model",),2,h))
