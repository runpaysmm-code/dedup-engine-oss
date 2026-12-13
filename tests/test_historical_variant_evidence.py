"""Regression controls for the current-job V1.2 variant bridge."""
import copy
import unittest
from types import SimpleNamespace

from dedup_engine.matching.variant_evidence import build_variant_postprocessor


class HistoricalVariantEvidenceTest(unittest.TestCase):
    def fixture(self):
        general = (1, "finish")
        detail = (1, "finish detail")
        quantity = (1, "capacity")
        family = ("series", "x")
        fields = [quantity, (1, "feature1"), (1, "feature2"),
                  (1, "feature3"), (1, "feature4")]
        state = {
            "original": {"filters": {general, detail},
                         "tails": {0: {"anchor": family, "fragment": "icyblue"},
                                   1: {"anchor": family, "fragment": "orchid"}},
                         "global_values": {general: {"blue", "purple"},
                                           detail: {"orchid", "navy"}}},
            "signatures": {i: {"known": True, "anchor": family} for i in (0, 1)},
            "raw": {0: {}, 1: {general: {"purple"}, detail: {"orchid"}}},
            "relations": {(detail, general)},
            "family_values": {(general, family): {"blue", "purple"},
                              (detail, family): {"orchid", "navy"}},
            "hierarchy": {},
        }
        def rank(field, query, targets):
            # Synthetic semantic callback: only the unambiguous base token
            # is supported. No detailed equivalence is asserted.
            rows = [(0.96 if field == general and query == "blue" and t == "blue"
                     else 0.4, t, query) for t in targets]
            return sorted(rows, reverse=True)
        engine = SimpleNamespace(
            variant_state=state, rank_values=rank,
            segment_fragment=lambda f, q: ["icy blue"] if q == "icyblue" else [],
            title_units=set(),
            categories={0: 1, 1: 1}, stores={0: "a", 1: "b"},
            products=[{"title": "series x icyblue"}, {"title": "series x orchid"}],
        )
        numeric = SimpleNamespace(
            products=[{"category_id": 1, "store_id": 10},
                      {"category_id": 1, "store_id": 20}],
            fields={0: {quantity: {("capacity a", "32 gb")}},
                    1: {quantity: {("capacity b", "32 gb")}}},
            roles={(1, 20, "capacity b"): frozenset({family})},
        )
        result = {"status": "variant_unresolved", "hard": [], "soft": [],
                  "ratio": 1., "score": 12.,
                  "matched": [(f, ["same"], 2.) for f in fields],
                  "variant_unknown": [(general, [], ["purple"], "missing_variant_evidence"),
                                      (detail, [], ["orchid"], "missing_variant_evidence")]}
        return engine, numeric, result

    def test_exclude_only_supported_competitor(self):
        e, n, r = self.fixture()
        before = copy.deepcopy(r)
        post, audit = build_variant_postprocessor(e, {"pair_results": {}}, n)
        self.assertEqual(post(0, 1, r)["status"], "variant_contrast_review")
        self.assertEqual(r, before)
        self.assertIn("competitor_review", [x["kind"] for x in audit])

    def test_numeric_mismatch_and_missing_role_abstain(self):
        for mode in ("different", "missing"):
            e, n, r = self.fixture()
            if mode == "different":
                n.fields[1][(1, "capacity")] = {("capacity b", "64 gb")}
            else:
                n.roles.clear()
            post, audit = build_variant_postprocessor(e, {"pair_results": {}}, n)
            self.assertEqual(post(0, 1, r), r)
            self.assertNotIn("competitor_review", [x["kind"] for x in audit])

    def test_preserve_hard_and_eligible(self):
        for status in ("hard_conflict", "eligible", "insufficient_idf"):
            e, n, r = self.fixture()
            r["status"] = status
            post, audit = build_variant_postprocessor(e, {"pair_results": {}}, n)
            self.assertIs(post(0, 1, r), r)
            self.assertEqual(audit, [])

    def test_category_and_store_scope(self):
        for attr, value in (("categories", 2), ("stores", "a")):
            e, n, r = self.fixture()
            getattr(e, attr)[1] = value
            post, _ = build_variant_postprocessor(e, {"pair_results": {}}, n)
            self.assertEqual(post(0, 1, r), r)

    def test_fresh_job_does_not_reuse_proposals(self):
        e, n, r = self.fixture()
        post, _ = build_variant_postprocessor(e, {"pair_results": {}}, n)
        self.assertEqual(post(0, 1, r)["status"], "variant_contrast_review")
        e2, n2, r2 = self.fixture()
        e2.rank_values = lambda f, q, vs: [(0.4, t, q) for t in sorted(vs)]
        post2, _ = build_variant_postprocessor(e2, {"pair_results": {}}, n2)
        self.assertEqual(post2(0, 1, r2), r2)


if __name__ == "__main__":
    unittest.main()
