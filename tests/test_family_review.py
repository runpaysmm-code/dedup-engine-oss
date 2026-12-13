"""Family boundary, consensus, and isolation controls."""
import copy
import unittest
from dedup_engine.learning.family_validation import classify, collect_profiles
from dedup_engine.learning.family_boundary import refine
from dedup_engine.canonical.cross_product_consensus import inspect_row
from dedup_engine.catalog.family_review import evaluate_family_review


class FamilyReviewTests(unittest.TestCase):
    def test_duplicate_offers_are_not_distinct_groups(self):
        stores = {"a":{"values":{("x",):[0,1]}}, "b":{"values":{("x",):[2,3]}}}
        result=classify(stores,{0:0,1:0,2:0,3:0})
        self.assertEqual(result["classification"],"insufficient_evidence")

    def test_variation_requires_independent_support(self):
        stores = {"a":{"values":{("x",):[0,1],("y",):[2,3]}},
                  "b":{"values":{("x",):[4,5],("y",):[6,7]}}}
        self.assertEqual(classify(stores,{p:p for p in range(8)})["classification"],"supported_variation")

    def test_consensus_holds_out_conflicting_groups(self):
        row={"stores":{"a":{"values":{("x",):[0,2,4,6]}},
                       "b":{"values":{("y",):[1],("x",):[3,5,7]}}}}
        groups={0:0,1:0,2:2,3:2,4:4,5:4,6:6,7:6}
        products=[{"title":"","url_product":""} for _ in groups]
        adaptive=classify(row["stores"],groups)
        out=inspect_row(row,groups,products,adaptive)
        self.assertEqual(out["reviews"][0]["status"],"consensus_candidate_review")
        self.assertEqual(out["reviews"][0]["candidate"],("x",))
        blocked=inspect_row(row,groups,products,adaptive,suspect=True)
        self.assertEqual(blocked["reviews"][0]["status"],"family_scope_review")
        self.assertIsNone(blocked["reviews"][0]["candidate"])

    def fixture(self):
        products=[{"title":"Series 1","url_product":"https://example.com/series-1"} for _ in range(4)]
        products += [{"title":"Series 1 Plus","url_product":"https://example.com/series-1-plus"} for _ in range(2)]
        sig={i:{"known":True,"anchor":("series","1"),"raw_confirmed":i<4} for i in range(6)}
        raw={i:{(1,"field a"):{("old" if i<4 else "new")},
                (1,"field b"):{("small" if i<4 else "large")}} for i in range(6)}
        cats={i:1 for i in range(6)}
        stores={0:"a",1:"b",2:"a",3:"b",4:"a",5:"b"}
        canonical=[{"members":[i]} for i in range(6)]
        return products,sig,raw,cats,stores,canonical

    def test_boundary_is_provisional_without_mutation(self):
        p,s,raw,cats,stores,c=self.fixture()
        before=copy.deepcopy(s)
        r=refine(p,s,cats,{},raw,c)
        self.assertEqual(len(r["accepted"]),1)
        self.assertEqual(r["signatures"][4]["anchor"],("series","1","plus"))
        self.assertTrue(r["signatures"][4]["boundary_provisional"])
        self.assertEqual(s,before)
        c=[{"members":[0,4]}]+[{"members":[i]} for i in (1,2,3,5)]
        r=refine(p,s,cats,{},raw,c)
        self.assertEqual(r["accepted"],[])

    def test_review_is_diagnostic_and_repeatable(self):
        p,s,raw,cats,stores,c=self.fixture()
        state=dict(raw=raw,signatures=s,vocabulary={})
        before=copy.deepcopy((p,state,c))
        a=evaluate_family_review(p,c,state,cats,stores)
        b=evaluate_family_review(p,c,state,cats,stores)
        self.assertEqual(a,b)
        self.assertEqual((p,state,c),before)
        self.assertEqual(a["summary"]["public_changes"],0)
        self.assertEqual(a["summary"]["provisional_offers"],2)

if __name__=="__main__":
    unittest.main()
