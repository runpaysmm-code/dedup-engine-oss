import unittest
from types import SimpleNamespace
from dedup_engine.matching.variant_competitor import apply_competitor_contrast

D,G,N=(1,"detail"),(1,"general"),(1,"capacity")

class CompetitorTests(unittest.TestCase):
    def fixture(self):
        raw={0:{N:{"128 gb"}},1:{D:{"graph"},G:{"gray"},N:{"128 gb"}},2:{D:{"white"},G:{"white"},N:{"128 gb"}}}
        state={"raw":raw,"signatures":{i:{"known":True,"raw_confirmed":True,"anchor":("family",)} for i in raw},
               "relations":{(D,G)},"original":{"filters":{N}}}
        stores={0:1,1:2,2:2}
        cats={i:1 for i in raw}
        guard=SimpleNamespace(fields={i:{N:{("capacity","128 gb")}} for i in raw},roles={},
                              products=[{"store_id":stores[i],"category_id":1} for i in raw])
        eligible=dict(status="eligible",hard=[],variant_unknown=[],matched=[(N,["128 gb"],2)],score=10)
        unresolved=dict(eligible,status="variant_unresolved",variant_unknown=[(D,[],["white"],"missing_variant_evidence"),(G,[],["white"],"missing_variant_evidence")])
        events=[dict(kind="variant_recovery",source=0,target=1,pair=(0,1),fragment="graph",resolved_fields=(D,G),proposals={D:"graph",G:"gray"})]
        return {(0,1):eligible,(0,2):unresolved},events,state,stores,cats,guard

    def test_contrast_only_unresolved_competitor(self):
        args=self.fixture()
        self.assertEqual(set(apply_competitor_contrast(*args)),{(0,2)})
        self.assertEqual(args[0][0,2]["status"],"variant_unresolved")
        args[0][0,2]["status"]="eligible"
        self.assertEqual(apply_competitor_contrast(*args),{})

    def test_no_family_quantity_or_explicit_conflicts(self):
        args=self.fixture()
        args[2]["signatures"][2]["anchor"]=("other",)
        self.assertEqual(apply_competitor_contrast(*args),{})
        args=self.fixture()
        args[-1].fields[2][N]={("capacity","256 gb")}
        self.assertEqual(apply_competitor_contrast(*args),{})
        args=self.fixture()
        args[2]["raw"][0][G]={"white"}
        self.assertEqual(apply_competitor_contrast(*args),{})

    def test_require_both_fields_and_preserve_hard_veto(self):
        args=self.fixture()
        args[1][0]["resolved_fields"]=(D,)
        self.assertEqual(apply_competitor_contrast(*args),{})
        args=self.fixture()
        args[0][0,2]["hard"]=[("conflict",)]
        self.assertEqual(apply_competitor_contrast(*args),{})
        args=self.fixture()
        args[2]["raw"][2][G]={"gray"}
        self.assertEqual(apply_competitor_contrast(*args),{})
