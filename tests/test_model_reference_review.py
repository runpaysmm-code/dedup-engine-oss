"""Original Model reference is separate from suffix equivalence and publication."""
import copy
import unittest
from dedup_engine.catalog.model_reference_review import review_model_reference, suffix_evidence, brand_anchor_counts, brand_public_reason


def fixture(suffix="7x", explicit_suffix=False, value="yes"):
    rows=[({"id":0,"category":1,"store":1,"title":"Arven R2 "+suffix,
           "attrs":{suffix+" (capability)":value}},{"brand":(None,False),"model":(None,False)}),
          ({"id":1,"category":1,"store":2,"title":"Arven R2","attrs":{"class":suffix}},
           {"brand":(None,False),"model":("r2",False)})]
    obs=[{"brand":None,"brand_status":"BRAND_CANDIDATE","model_status":"MODEL_CANDIDATE",
          "original_model_values":[],"adaptive_identity_review":{"brand_candidate":"arven","model_candidate":"r2 "+suffix}},
         {"brand":None,"brand_status":"BRAND_CANDIDATE","model_status":"MODEL_CANDIDATE",
          "original_model_values":["r2"],"adaptive_identity_review":{"brand_candidate":"arven","model_candidate":"r2"}}]
    return rows,obs


class ReferenceReviewTests(unittest.TestCase):
    def test_corroborated_suffix_is_not_an_alias(self):
        rows,obs=fixture()
        before=copy.deepcopy((rows,obs))
        r=review_model_reference(rows,obs)
        self.assertEqual(r["reference"],"r2")
        self.assertEqual(r["status"],"corroborated_attribute_suffix_review")
        self.assertFalse(r["public_eligible"])
        self.assertEqual((rows,obs),before)

    def test_false_or_unknown_suffix(self):
        rows,obs=fixture(value="no")
        r=review_model_reference(rows,obs)
        self.assertEqual(r["status"],"original_reference_suffix_unresolved")
        self.assertTrue(r["suffix_reviews"][0]["contradictory"])
        rows,obs=fixture("16 1tb")
        rows[0][0]["attrs"]={}
        self.assertEqual(review_model_reference(rows,obs)["status"],"original_reference_suffix_unresolved")

    def test_different_model_and_original_conflict(self):
        rows,obs=fixture()
        obs[0]["adaptive_identity_review"]["model_candidate"]="r3"
        self.assertIsNone(review_model_reference(rows,obs)["reference"])
        rows,obs=fixture()
        obs[0]["original_model_values"]=["r2 7x"]
        self.assertEqual(review_model_reference(rows,obs)["status"],"no_unique_original_model")

    def test_brand_role_anchor_is_not_structural_agreement(self):
        rows,obs=fixture()
        a=brand_anchor_counts(rows,obs)
        self.assertEqual(brand_public_reason(rows[0][0],obs[0],a),"no_explicit_brand_role_anchors_in_category")
        rows[1][1]["brand"]=("arven",False)
        obs[1].update(brand="arven",brand_status="BRAND_CONFIRMED")
        a=brand_anchor_counts(rows,obs)
        self.assertEqual(brand_public_reason(rows[0][0],obs[0],a),"candidate_does_not_meet_existing_public_evidence_gate")
        self.assertEqual(brand_public_reason(rows[1][0],obs[1],a),"existing_eligible_brand")

    def test_reject_same_store_and_ambiguous_title(self):
        rows,obs=fixture()
        rows[1][0]["store"]=1
        self.assertEqual(review_model_reference(rows,obs)["status"],"no_independent_store")
        rows,obs=fixture()
        rows[0][0]["title"]="Arven Arven R2 7x"
        self.assertEqual(review_model_reference(rows,obs)["status"],"incompatible_model_spans")


    def test_normalized_slash_quantity_suffix_is_review_only(self):
        rows,obs=fixture("16 1tb")
        rows[0][0]["title"]="Arven R2 16/1TB"
        rows[0][0]["attrs"]={"capacity a":"16 GB","capacity b":"1000 GB"}
        rows[1][0]["attrs"]={"size a":"16 GB","size b(GB)":"1024"}
        r=review_model_reference(rows,obs)
        self.assertEqual(r["status"],"corroborated_attribute_suffix_review")
        self.assertEqual(r["suffix_reviews"][0]["normalized_quantities"],("16 gb","1 tb"))
        self.assertFalse(r["public_eligible"])
        rows[1][0]["attrs"]["size b(GB)"]="512"
        self.assertEqual(review_model_reference(rows,obs)["status"],"original_reference_suffix_unresolved")
        rows[1][0]["attrs"]["size b(GB)"]="1024"
        rows[0][0]["attrs"]["another"]="16 GB"
        self.assertEqual(review_model_reference(rows,obs)["status"],"original_reference_suffix_unresolved")
        del rows[0][0]["attrs"]["another"]
        rows[0][0]["title"]="Arven R2 16 1TB"
        self.assertEqual(review_model_reference(rows,obs)["status"],"original_reference_suffix_unresolved")
