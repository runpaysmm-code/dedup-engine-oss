"""Candidate-only cascade, cached parity and job isolation."""
import copy
import unittest
from dedup_engine.catalog.run_local import build_catalog_with_identity_review, _adapt
from dedup_engine.extraction.identity.adaptive_brand_cascade import evaluate_cascade, aligned_model_candidate
from dedup_engine.extraction.identity.cascade_context import CascadeContext
from test_identity_review import fixture, product, singles


class AdaptiveCascadeTests(unittest.TestCase):
    def observations(self, rows):
        out,_=build_catalog_with_identity_review(rows,singles(rows))
        return [_adapt(i,p) for i,p in enumerate(rows)],[p["identity"]["offers"][0] for p in out["products"]]

    def test_candidate_only_public_parity(self):
        rows=fixture()
        before=copy.deepcopy(rows)
        base,_=build_catalog_with_identity_review(rows,singles(rows))
        candidate,counts=build_catalog_with_identity_review(rows,singles(rows),adaptive_cascade=True)
        self.assertEqual(base["filters"],candidate["filters"])
        self.assertEqual(rows,before)
        self.assertEqual(counts["identity_review"]["adaptive_brand_candidates"],len(rows))
        self.assertTrue(all("brand" not in p and "model" not in p for p in candidate["products"]))
        self.assertTrue(all(not p["identity"]["offers"][0]["adaptive_identity_review"]["public_eligible"] for p in candidate["products"]))

    def test_cached_and_uncached_and_reverse_parity(self):
        rows=fixture()
        adapted,obs=self.observations(rows)
        first=evaluate_cascade(adapted,obs)
        self.assertEqual(first,evaluate_cascade(adapted,obs,cache_enabled=False))
        self.assertEqual(first,tuple(reversed(evaluate_cascade(list(reversed(adapted)),list(reversed(obs))))))
        single=self.observations([product(1,"Unseen","R1",explicit_model=False)])
        self.assertFalse(evaluate_cascade(*single)[0]["brand_candidate"])
        self.assertEqual(first,evaluate_cascade(adapted,obs))

    def test_cache_bounded_and_cleared(self):
        ctx=CascadeContext([],[],max_cache=1)
        ctx.tok("alpha beta");ctx.tok("gamma delta")
        self.assertEqual(len(ctx._tokens),1)
        ctx.close()
        self.assertEqual(ctx._tokens,{})
        self.assertEqual(ctx.adapted,())

    def test_model_requires_brand_alignment(self):
        rows=[product(1,"Arven","R1")]
        row,fields=_adapt(0,rows[0])
        obs={"brand_status":"BRAND_CANDIDATE","brand_candidate":"arven","model_candidate":"r1"}
        self.assertEqual(aligned_model_candidate(row,fields,obs,"arven")[0],"r1")
        self.assertIsNone(aligned_model_candidate(row,fields,obs,"different")[0])
        self.assertIsNone(aligned_model_candidate(row,fields,obs,None)[0])


if __name__=="__main__":
    unittest.main()
