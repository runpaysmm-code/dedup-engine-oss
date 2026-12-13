"""Identity review is separate from filter eligibility and matching."""
import copy
import unittest

from dedup_engine.catalog.run_local import (
    build_public_catalog, build_catalog_with_identity_review,
    build_public_catalog_with_reference_fallback,
)
from dedup_engine.catalog.identity_review import combine_review_tags


def product(store, name, model, *, explicit_brand=False, explicit_model=True,
            prefix=None, category=1, url=None, tail=""):
    prefix = prefix if prefix is not None else ("item" if store==1 else "article")
    title = f"{prefix} {name} {model} {tail}".strip()
    attrs = {}
    if explicit_brand: attrs["Brand"] = name
    if explicit_model: attrs["Model"] = model
    return {"category_id":category,"store_id":store,"title":title,
            "url_product":url if url is not None else "https://fixture.invalid/"+title.replace(" ","-"),
            "specifications":attrs}


def fixture(explicit_brand=False):
    return [product(s,b,m,explicit_brand=explicit_brand) for s in (1,2)
            for b in ("Arven","Beral") for m in ("R12","R15")]


def singles(rows):
    return [[i] for i in range(len(rows))]


class IdentityReviewTests(unittest.TestCase):
    def test_cold_start_role_ambiguity(self):
        # Same observable inputs could describe families rather than brands.
        # Explicit Model anchors and URL agreement do not distinguish them.
        rows=fixture()
        out, counts=build_catalog_with_identity_review(rows,singles(rows))
        self.assertFalse(out["filters"]["brand"])
        self.assertFalse(out["filters"]["model"])
        self.assertTrue(all(i["identity"]["brand_status"]=="BRAND_CANDIDATE" for i in out["products"]))
        self.assertTrue(all(i["identity"]["offers"][0]["model_anchor_corroborates_slot"] for i in out["products"]))
        self.assertTrue(all("brand_unconfirmed" in i["identity_review_tags"] for i in out["products"]))

    def test_unknown_brand_no_model_candidate(self):
        rows=[product(1,"Unseen","R12")]
        out,_=build_catalog_with_identity_review(rows,[[0]])
        i=out["products"][0]
        self.assertEqual(i["identity"]["brand_status"],"NO_BRAND")
        self.assertEqual(i["identity"]["model_status"],"MODEL_BLOCKED_BY_BRAND")
        self.assertEqual(i["identity"]["model_candidates"],[])
        self.assertEqual(i["identity"]["offers"][0]["original_model_values"],["r12"])

    def test_confirmed_brand_model_optional(self):
        rows=[product(1,"Arven","R12",explicit_brand=True,explicit_model=False)]
        out,_=build_catalog_with_identity_review(rows,[[0]])
        i=out["products"][0]
        self.assertEqual(i["brand"],"arven")
        self.assertNotIn("model",i)
        self.assertIn(i["identity"]["model_status"],{"MODEL_CANDIDATE","MODEL_UNRESOLVED"})

    def test_reference_model_recomputed(self):
        rows=[product(s,b,m,explicit_brand=True) for s in (1,2)
              for b in ("North Star","Blue Oak") for m in ("A1","B2")]
        rows.append(product(1,"North Star","C3"))
        old=build_public_catalog(rows,singles(rows))
        new,counts=build_public_catalog_with_reference_fallback(rows,singles(rows))
        self.assertNotIn("brand",old["products"][-1])
        self.assertEqual(new["products"][-1]["brand"],"north star")
        self.assertEqual(new["products"][-1]["model"],"c3")
        out,_=build_catalog_with_identity_review(rows,singles(rows))
        self.assertEqual(out["products"][-1]["identity"]["model_status"],"MODEL_CONFIRMED")
        self.assertTrue(any(f["brand"]=="north star" and f["model"]=="c3" for f in out["filters"]["model"]))

    def test_model_conflict_does_not_block_brand(self):
        rows=[product(1,"Arven","R12",explicit_brand=True)]
        rows[0]["specifications"]=[{"name":"Brand","value":"Arven"},
                                  {"name":"Model","value":"R12"},
                                  {"name":"Model","value":"R15"}]
        out,_=build_catalog_with_identity_review(rows,[[0]])
        i=out["products"][0]
        self.assertEqual(i["brand"],"arven")
        self.assertNotIn("model",i)
        self.assertIn("model_conflict",i["identity_review_tags"])

    def test_conflicting_brands_are_not_published(self):
        rows=[product(1,"Arven","R12",explicit_brand=True)]
        rows[0]["specifications"]=[{"name":"Brand","value":"Arven"},
                                  {"name":"Manufacturer","value":"Beral"},
                                  {"name":"Model","value":"R12"}]
        out,_=build_catalog_with_identity_review(rows,[[0]])
        i=out["products"][0]
        self.assertNotIn("brand",i)
        self.assertIn("brand_conflict",i["identity_review_tags"])
        self.assertEqual(i["identity"]["offers"][0]["original_brand_values"],["arven","beral"])

    def test_review_union(self):
        out={"products":[{"review_tags":["soft_conflict"],
                           "identity_review_tags":["brand_unconfirmed"]}]}
        combine_review_tags(out)
        self.assertEqual(out["products"][0]["review_tags"],["brand_unconfirmed","soft_conflict"])
        self.assertTrue(out["products"][0]["review_required"])

    def test_isolation_immutable(self):
        rows=fixture()
        before=copy.deepcopy(rows)
        a=build_catalog_with_identity_review(rows,singles(rows))
        empty=build_catalog_with_identity_review([],[])
        self.assertEqual(empty[0]["products"],[])
        b=build_catalog_with_identity_review(rows,singles(rows))
        self.assertEqual(a,b)
        self.assertEqual(rows,before)

    def test_group_model_candidate_disagreement(self):
        rows=fixture()
        # Two different Model candidates in an already supplied partition are
        # diagnostic only. Explicit contradictions take precedence.
        groups=[[0,1]]+[[i] for i in range(2,len(rows))]
        out,_=build_catalog_with_identity_review(rows,groups)
        i=out["products"][0]
        self.assertNotIn("model",i)
        self.assertEqual(i["identity"]["model_status"],"MODEL_CONFLICT")

    def test_reference_reason(self):
        rows=[product(s,b,m,explicit_brand=True) for s in (1,2)
              for b in ("North Star","Blue Oak") for m in ("A1","B2")]
        rows.append(product(1,"North Star","C3"))
        out,_=build_catalog_with_identity_review(rows,singles(rows))
        self.assertEqual(out["products"][-1]["identity"]["offers"][0]["brand_reason"],
                         "structured_reference_fallback")

    def test_nonnumeric_learned_boundary(self):
        rows=fixture(True)
        for r in rows:
            r["title"] += " matte"
            r["specifications"]["Finish"]="matte"
            r["url_product"] += "-matte"
        target=product(1,"Arven","R12",explicit_brand=True,explicit_model=False,tail="satin")
        target["specifications"]["Finish"]="satin"
        rows.append(target)
        out,_=build_catalog_with_identity_review(rows,singles(rows))
        self.assertEqual(out["products"][-1]["identity"]["model_candidates"],["r12"])
        self.assertNotIn("model",out["products"][-1])

    def test_partition_and_group_conflict(self):
        rows=[product(1,"Arven","R12",explicit_brand=True),
              product(2,"Beral","R12",explicit_brand=True)]
        out,_=build_catalog_with_identity_review(rows,[[0,1]])
        self.assertEqual(out["products"][0]["members"],[0,1])
        self.assertNotIn("brand",out["products"][0])
        self.assertIn("brand_conflict",out["products"][0]["identity_review_tags"])
        with self.assertRaises(ValueError):
            build_catalog_with_identity_review(rows,[[0]])

    def test_model_candidate_not_published(self):
        rows=fixture(True)
        rows.append(product(1,"Arven","R12",explicit_brand=True,explicit_model=False))
        out,_=build_catalog_with_identity_review(rows,singles(rows))
        i=out["products"][-1]
        self.assertEqual(i["brand"],"arven")
        self.assertNotIn("model",i)
        self.assertEqual(i["identity"]["model_candidates"],["r12"])
        self.assertIn("model_unconfirmed",i["identity_review_tags"])


if __name__=="__main__":unittest.main()
