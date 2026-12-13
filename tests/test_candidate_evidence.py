"""T19 integration: preserve public identity while expanding review evidence."""
import copy
import gc
import random
import unittest
import weakref
from unittest.mock import patch

from dedup_engine.catalog.run_local import build_catalog_with_identity_review, build_public_catalog_with_reference_fallback
from dedup_engine.catalog import candidate_evidence as evidence_module
from test_identity_review import product, singles


def rows(stores=(1,), brands=("Arven", "Beral"), explicit=False):
    return [product(s,b,m,explicit_brand=explicit,prefix="device" if s==1 else "article")
            for s in stores for b in brands for m in ("R12","R15")]


def view(catalog):
    return {"products":[{k:v for k,v in p.items() if k not in ("identity","identity_review_tags")}
                        for p in catalog["products"]], "filters":catalog["filters"]}


def offer(catalog, i):
    return next(o for p in catalog["products"] for o in p["identity"]["offers"] if o["offer_id"]==i)


class CandidateEvidenceTests(unittest.TestCase):
    def run_case(self, data, groups=None):
        groups=singles(data) if groups is None else groups
        before=copy.deepcopy(data)
        expected,_=build_public_catalog_with_reference_fallback(data,groups)
        actual,_=build_catalog_with_identity_review(data,groups)
        self.assertEqual(view(actual),expected)
        self.assertEqual(data,before)
        self.assertEqual(sorted(i for p in actual["products"] for i in p["members"]),list(range(len(data))))
        return actual

    def test_model_anchor_single_store(self):
        data=rows()
        out=self.run_case(data)
        for i,p in enumerate(data):
            o=offer(out,i)
            self.assertEqual(o["brand_status"],"BRAND_CANDIDATE")
            self.assertEqual(o["brand_candidate"],p["title"].split()[1].lower())
            self.assertEqual(o["candidate_evidence"]["resolution"],"recovered")
            self.assertEqual(o["candidate_evidence"]["supporting_distinct_models"],2)
            self.assertEqual(o["candidate_evidence"]["supporting_other_models"],1)
            self.assertEqual(o["model_status"],"MODEL_CANDIDATE")
        self.assertFalse(out["filters"]["brand"])
        self.assertFalse(out["filters"]["model"])

    def test_one_store_multiword(self):
        out=self.run_case(rows(brands=("North Star","Blue Oak")))
        self.assertEqual(offer(out,0)["brand_candidate"],"north star")

    def test_multitoken_disagreement(self):
        out=self.run_case(rows((1,2),("North Star","Blue Oak")))
        o=offer(out,0)
        self.assertEqual(o["brand_candidate"],"north")
        self.assertEqual(o["candidate_evidence"]["alternatives"],["north","north star"])
        self.assertIsNone(o["candidate_evidence"]["selected_candidate"])
        self.assertTrue(o["candidate_evidence"]["longer_anchored_alternative"])
        self.assertIn("brand_candidate_disagreement",out["products"][0]["identity_review_tags"])
        self.assertEqual(out["products"][0]["identity"]["brand_candidate_alternatives"],["north","north star"])

    def test_known_brand_without_model(self):
        data=rows()
        data.append(product(1,"Arven","C34",prefix="device",explicit_model=False))
        o=offer(self.run_case(data),len(data)-1)
        self.assertEqual(o["brand_candidate"],"arven")
        self.assertEqual(o["brand_reason"],"known_anchor_fallback")
        self.assertFalse(o["candidate_evidence"]["adjacent_original_model"])
        self.assertEqual(o["candidate_evidence"]["supporting_other_models"],2)

    def test_weak_unseen_multitoken_without_model(self):
        data=rows()
        data.append(product(1,"Rare Name","C34",prefix="device",explicit_model=False))
        o=offer(self.run_case(data),len(data)-1)
        self.assertIsNone(o["brand_candidate"])
        self.assertEqual(o["candidate_evidence"]["resolution"],"weak_alternative")
        self.assertEqual(o["candidate_evidence"]["alternatives"],["rare"])
        self.assertIsNone(o["candidate_evidence"]["selected_candidate"])

    def test_family_relation_not_literal_alternative(self):
        data=[product(s,b,f"{fam} {m}",prefix="device" if s==1 else "article")
              for s in (1,2) for b,fam in (("Arven","Series"),("Beral","Line")) for m in ("R12","R15")]
        data.append(product(1,"Series","R34",prefix="device",explicit_model=False))
        out=self.run_case(data)
        o=offer(out,len(data)-1)
        ev=o["candidate_evidence"]
        self.assertEqual(ev["legacy_source"],"learned_family")
        self.assertFalse(ev["legacy_literal_title"])
        self.assertEqual(ev["alternatives"],["arven","series"])
        self.assertIsNone(ev["selected_candidate"])
        self.assertIsNone(o["model_candidate"])
        self.assertEqual(o["model_reason"],"brand_candidate_disagreement")

    def test_nonliteral_family_does_not_recover_missing_brand(self):
        data=[product(1,b,f"{fam} {m}",prefix="device")
              for b,fam in (("Arven","Series"),("Beral","Line")) for m in ("R12","R15")]
        data.append(product(1,"Series","R34",prefix="device",explicit_model=False))
        o=offer(self.run_case(data),len(data)-1)
        self.assertIsNone(o["brand_candidate"])
        self.assertEqual(o["candidate_evidence"]["alternatives"],["arven"])
        self.assertEqual(o["candidate_evidence"]["resolution"],"weak_alternative")

    def test_weak_agreement_retains_rare_candidate(self):
        data=rows((1,2))
        data.append(product(1,"Rare","C34",prefix="device",explicit_model=False))
        o=offer(self.run_case(data),len(data)-1)
        self.assertEqual(o["brand_candidate"],"rare")
        self.assertEqual(o["candidate_evidence"]["resolution"],"weak_agreement")
        self.assertIsNone(o["candidate_evidence"]["selected_candidate"])

    def test_duplicate_rows_do_not_create_independent_models(self):
        data=rows()
        data.extend(copy.deepcopy(data[:1])*8)
        o=offer(self.run_case(data),0)
        self.assertEqual(o["candidate_evidence"]["supporting_distinct_models"],2)
        self.assertEqual(o["candidate_evidence"]["supporting_other_models"],1)

    def test_no_cross_category_reuse(self):
        data=rows()
        data.append(product(1,"Arven","C34",prefix="device",explicit_model=False,category=2))
        o=offer(self.run_case(data),len(data)-1)
        self.assertIsNone(o["brand_candidate"])
        self.assertEqual(o["candidate_evidence"]["supporting_distinct_models"],0)

    def test_missing_category_not_learned(self):
        data=rows()
        for p in data:p["category_id"]=None
        self.assertTrue(all(offer(self.run_case(data),i)["candidate_evidence"]["resolution"]=="none" for i in range(len(data))))

    def test_explicit_conflict_never_overridden(self):
        data=rows()
        data.append(product(1,"Arven","C34",prefix="device"))
        data[-1]["specifications"].update(Brand="Arven",Manufacturer="Beral")
        o=offer(self.run_case(data),len(data)-1)
        self.assertEqual(o["brand_status"],"BRAND_CONFLICT")
        self.assertEqual(o["candidate_evidence"]["resolution"],"blocked_conflict")
        self.assertIsNone(o["brand_candidate"])

    def test_model_conflict_preserves_brand(self):
        data=rows(explicit=True)
        data[0]["specifications"]=[{"name":"Brand","value":"Arven"},{"name":"Model","value":"R12"},{"name":"Model","value":"R15"}]
        o=offer(self.run_case(data),0)
        self.assertEqual(o["brand"],"arven")
        self.assertEqual(o["model_status"],"MODEL_CONFLICT")
        self.assertEqual(o["original_model_values"],["r12","r15"])

    def test_explicit_missing_from_title_is_review_only(self):
        data=[product(1,"Arven","R12",explicit_brand=True)]
        data[0]["title"]="device R12"
        data[0]["url_product"]="https://fixture.invalid/device-r12"
        out=self.run_case(data)
        self.assertEqual(out["products"][0]["brand"],"arven")
        self.assertIn("brand_attribute_uncorroborated",out["products"][0]["identity_review_tags"])

    def test_explicit_overlap_is_review_only(self):
        data=[product(1,"Arven","R12",explicit_brand=True)]
        data[0]["specifications"]["Brand"]="R12"
        out=self.run_case(data)
        self.assertEqual(out["products"][0]["brand"],"r12")
        self.assertNotIn("model",out["products"][0])
        self.assertIn("brand_model_value_overlap",out["products"][0]["identity_review_tags"])

    def test_invalid_explicit_does_not_hide_product(self):
        data=rows()
        data[0]["specifications"]["Brand"]="unknown"
        o=offer(self.run_case(data),0)
        self.assertEqual(o["brand_candidate"],"arven")
        self.assertIsNone(o["brand"])

    def test_partition_independence(self):
        data=rows()
        a=self.run_case(data)
        b=self.run_case(data,[[0,1],[2,3]])
        self.assertEqual([offer(a,i) for i in range(len(data))],[offer(b,i) for i in range(len(data))])

    def test_order_and_job_isolation(self):
        data=rows()
        a=self.run_case(data)
        order=list(range(len(data)))
        random.Random(7).shuffle(order)
        b=self.run_case([data[i] for i in order])
        def noid(o):return {k:v for k,v in o.items() if k!="offer_id"}
        self.assertEqual([noid(offer(a,i)) for i in order],[noid(offer(b,i)) for i in range(len(data))])
        self.run_case([product(1,"Unrelated","Q99",category=9)])
        self.assertEqual(a,self.run_case(data))

    def test_engine_lifetime(self):
        refs=[]
        engine=evidence_module.EngineV22
        def factory(*a,**k):
            e=engine(*a,**k)
            refs.append(weakref.ref(e))
            return e
        with patch.object(evidence_module,"EngineV22",side_effect=factory):
            self.run_case(rows())
        gc.collect()
        self.assertTrue(refs)
        self.assertTrue(all(r() is None for r in refs))

    def test_engine_lifetime_on_error(self):
        refs=[]
        engine=evidence_module.EngineV22
        def factory(*a,**k):
            e=engine(*a,**k)
            refs.append(weakref.ref(e))
            def fail(row):raise ValueError("test failure")
            e.extract=fail
            return e
        with patch.object(evidence_module,"EngineV22",side_effect=factory):
            with self.assertRaises(ValueError):
                build_catalog_with_identity_review(rows(),singles(rows()))
        gc.collect()
        self.assertTrue(refs)
        self.assertTrue(all(r() is None for r in refs))

    def test_same_observations_can_be_families(self):
        # Names here could describe family labels. Never publish any of them.
        out=self.run_case(rows())
        self.assertFalse(out["filters"]["brand"])
        self.assertFalse(out["filters"]["model"])

    def test_final_projection_preserves_independent_specifications(self):
        from test_canonical_review import fixture as spec_fixture, M, TRUE
        from dedup_engine.catalog.final_projection import project_final_catalog
        from dedup_engine.catalog.identity_review import combine_review_tags
        _,records,data,pairs=spec_fixture(["190 g","195 g","190 g"])
        for p in data:
            p["title"]="Device R12"
            p["url_product"]="https://fixture.invalid/device-r12"
            p["specifications"].update(Brand="Arven",Model="R12")
        groups=[list(range(len(data)))]
        raw=copy.deepcopy(data)
        a,_=build_public_catalog_with_reference_fallback(data,groups)
        b,_=build_catalog_with_identity_review(data,groups)
        def project(c):
            return project_final_catalog(c,records,data,{M},{},pairs,
                boolean_true=TRUE,compound_preservation=True,compound_formatter=True,
                canonical_review=True)
        a,ad,al=project(a)
        b,bd,bl=project(b)
        b=combine_review_tags(b)
        self.assertEqual(ad,bd)
        self.assertEqual(al,bl)
        self.assertEqual(a["filters"],b["filters"])
        for key in ("brand","model","members","specifications","conflicts"):
            self.assertEqual(a["products"][0][key],b["products"][0][key])
        self.assertEqual(b["products"][0]["brand"],"arven")
        self.assertIn("soft_conflict",b["products"][0]["review_tags"])
        self.assertIn("brand_attribute_uncorroborated",b["products"][0]["review_tags"])
        self.assertEqual(data,raw)

    def test_no_network_or_persistent_knowledge_io(self):
        data=rows()
        self.run_case(data)  # Import dependencies before denying I/O.
        with patch("socket.socket",side_effect=AssertionError("network")), \
             patch("socket.create_connection",side_effect=AssertionError("network")), \
             patch("builtins.open",side_effect=AssertionError("file I/O")), \
             patch("pathlib.Path.open",side_effect=AssertionError("file I/O")):
            out=self.run_case(data)
        self.assertEqual(offer(out,0)["brand_candidate"],"arven")

    def test_empty(self):
        out=self.run_case([])
        self.assertEqual(out["products"],[])


if __name__ == "__main__":unittest.main()
