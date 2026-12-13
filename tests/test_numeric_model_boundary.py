"""Controlled safety tests of run-local numeric Model candidate discovery."""
import unittest
from copy import deepcopy
from dedup_engine.extraction.identity.numeric_model_boundary import NumericBoundarySnapshot, observations

def row(model, tail="8/256GB", category=1, store=1, explicit=True, attrs=None):
    fields={"Capacity A":"8 GB","Capacity B":"256 GB"}
    if explicit:fields["Model"]=model
    if attrs:fields.update(attrs)
    return {"title":f"item Arven {model} {tail}", "attrs":fields,
            "category":category,"store":store}

def result(model, *, explicit=True, anchor=None, candidate=None, status="BRAND_CANDIDATE"):
    return {"brand":None,"brand_candidate":"arven","brand_status":status,"model":None,
            "original_model":model if explicit else None,"model_candidate":candidate or model,
            "v1_audit":{"model_audit":{"removed_prefix":"item arven","known_anchor":anchor if anchor is not None else model}}}

def fixture():
    models=["Q10","Q20","Q30"]
    return [row(m) for m in models],[result(m) for m in models]

class Tests(unittest.TestCase):
    def setUp(self):
        rows, labels=fixture()
        self.snapshot=NumericBoundarySnapshot(rows,labels)

    def propose(self, model="Q40 Ultra", tail="8/256GB", **kwargs):
        target=row(model,tail,explicit=False,**kwargs)
        candidate=model+" "+tail.replace("/"," ")
        return self.snapshot.propose(target,result(model,explicit=False,anchor="",candidate=candidate))[0]

    def test_unknown_model_preserves_suffix(self):
        self.assertEqual(self.propose(),"q40 ultra")
    def test_learned_role_resolves_numeric_collision(self):
        self.assertEqual(self.propose(attrs={"Sensor":"8 MP"}),"q40 ultra")
    def test_no_matching_attribute(self):
        self.assertIsNone(self.propose(tail="8/512GB"))
    def test_other_category(self):
        self.assertIsNone(self.propose(category=2))
    def test_other_store(self):
        self.assertIsNone(self.propose(store=2))
    def test_explicit_model_unchanged(self):
        self.assertIsNone(self.snapshot.propose(row("Q10"),result("Q10"))[0])
    def test_brand_conflict(self):
        self.assertIsNone(self.snapshot.propose(row("Q40",explicit=False),result("Q40",explicit=False,candidate="Q40 8 256GB",status="BRAND_CONFLICT"))[0])
    def test_no_brand(self):
        x=result("Q40",explicit=False,candidate="Q40 8 256GB")
        x["brand_candidate"]=None
        self.assertIsNone(self.snapshot.propose(row("Q40",explicit=False),x)[0])
    def test_duplicate_model_not_support(self):
        r,x=fixture()
        s=NumericBoundarySnapshot(r[:1]*4,x[:1]*4)
        self.assertIsNone(s.propose(row("Q40",explicit=False),result("Q40",explicit=False,candidate="Q40 8 256GB"))[0])
    def test_two_other_models_required(self):
        r,x=fixture()
        s=NumericBoundarySnapshot(r[:2],x[:2])
        self.assertIsNone(s.propose(row("Q10",explicit=False),result("Q10",explicit=False,candidate="Q10 8 256GB"))[0])
    def test_conflicting_training_roles_not_learned(self):
        r,x=fixture()
        for item in r:item["attrs"]["Sensor"]="8 MP"
        self.assertFalse(NumericBoundarySnapshot(r,x).support)
    def test_known_longer_identifier_protected(self):
        r,x=fixture()
        r.append(row("Q40 8 256GB",tail=""))
        x.append(result("Q40 8 256GB"))
        s=NumericBoundarySnapshot(r,x)
        target=row("Q40",explicit=False)
        self.assertIsNone(s.propose(target,result("Q40",explicit=False,candidate="Q40 8 256GB"))[0])
    def test_slash_not_split_if_left_unverified(self):
        self.assertFalse(list(observations(row("Q40","99/256GB",explicit=False))))
    def test_frozen_and_order_independent(self):
        r,x=fixture()
        self.assertEqual(self.snapshot.support,NumericBoundarySnapshot(r[::-1],x[::-1]).support)
        with self.assertRaises(TypeError):self.snapshot.support[1]=2
    def test_no_mutation(self):
        r,x=fixture();a,b=deepcopy(r),deepcopy(x)
        NumericBoundarySnapshot(r,x)
        self.assertEqual((r,x),(a,b))
    def test_empty_job_no_reuse(self):
        self.assertIsNone(NumericBoundarySnapshot([],[]).propose(row("Q40",explicit=False),result("Q40",explicit=False,candidate="Q40 8 256GB"))[0])
        self.assertEqual(self.propose(),"q40 ultra")
    def test_conflicting_model_attributes(self):
        target=row("Q40",explicit=False,attrs={"Model":"Q40","model":"Q41"})
        self.assertIsNone(self.snapshot.propose(target,result("Q40",explicit=False,candidate="Q40 8 256GB"))[0])
    def test_mismatched_prefix_rejected(self):
        target=row("Q40",explicit=False)
        x=result("Q40",explicit=False,candidate="Q40 8 256GB")
        x["v1_audit"]["model_audit"]["removed_prefix"]="wrong prefix"
        self.assertIsNone(self.snapshot.propose(target,x)[0])
    def test_unlearned_unit_not_equivalent(self):
        self.assertIsNone(self.propose(tail="8/1TB",attrs={"Capacity B":"1024 GB"}))

if __name__=="__main__":unittest.main()
