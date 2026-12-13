"""CPU controls using invented values and a deterministic semantic stub."""
from copy import deepcopy
import unittest

from dedup_engine.learning.hierarchical_values import Hierarchy
from collections import Counter, defaultdict
from dedup_engine.catalog.general_projection import freeze, project_general, apply_parents
from dedup_engine.catalog.global_value_recovery import rebuild_index


def published(data):
    vocab = defaultdict(set)
    for spec in data["filters"]["specification"]:
        vocab[spec["category_id"], spec["name"]].add(spec["value"])
    return vocab


def project(data, mapping):
    out = deepcopy(data)
    stats = Counter()
    apply_parents(out["products"], mapping, stats)
    rebuild_index(out)
    return out, stats


def extend(data, h, review, records):
    stats = Counter(unresolved=len(review))
    project_general(data["products"], h, review, {r["canonical_id"]: r for r in records},
                    published(data), stats)
    rebuild_index(data)
    assert stats["unresolved"] == sum("status" in r for r in review)
    return data, stats["new_fields"]


D, G = (8, "finish"), (8, "surface")


def catalog():
    products = []
    for i, (value, detail) in enumerate([
        ("linen", "grain"), ("linen pale", "weave"), ("linen pale", None),
        ("linen pale", None), (None, None), ("plain", "light"),
    ]):
        specs = [dict(category_id=8, name=f[1], values=[v])
                 for f, v in [(G, value), (D, detail)] if v]
        products.append(dict(id=i, members=[i], specifications=specs, review_required=i == 3))
    return project(dict(products=products, filters={"brand": {}, "model": []}), {})[0]


def learned(data, n=4, score=.91, general=G):
    raw, sig = {}, {}
    for i in range(n):
        raw[i] = {D: {"grain" if i < 2 else "weave"},
                  general: {"linen pale" if i % 2 else "linen"}}
        sig[i] = dict(known=True, anchor=("unit", i))
    def rank(field, query, targets):
        return [(score, v, query) for v in targets]
    return freeze(Hierarchy(raw, sig, [(D, general)], rank), published(data))


def ids(c, field, value):
    return {i for r in c["filters"]["specification"] if (r["category_id"], r["name"]) == field
            and r["value"] == value for i in r["canonical_ids"]}


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.c = catalog()
        self.mapping = learned(self.c)

    def test_missing_detail(self):
        out, stats = project(self.c, self.mapping)
        self.assertEqual(ids(out, G, "linen"), {0, 1, 2, 3})
        self.assertEqual(ids(out, D, "weave"), {1})
        self.assertEqual(stats["parent_fields"], 3)

    def test_unknown_stays_visible(self):
        out, _ = project(self.c, self.mapping)
        self.assertEqual(out["products"][4], self.c["products"][4])
        self.assertEqual(out["products"][3]["review_required"], True)

    def test_detail_ablation(self):
        for p in self.c["products"]:
            p["specifications"] = [s for s in p["specifications"] if s["name"] != D[1]]
        out, _ = project(self.c, self.mapping)
        self.assertEqual(ids(out, G, "linen"), {0, 1, 2, 3})

    def test_conflicting_detail(self):
        self.c["products"][1]["specifications"][1]["values"] = ["grain", "weave"]
        self.assertIn(1, ids(project(self.c, self.mapping)[0], G, "linen"))

    def test_weak_semantics(self):
        self.assertFalse(learned(self.c, score=.7))

    def test_sparse_evidence(self):
        self.assertFalse(learned(self.c, n=2))

    def test_mixed_bases(self):
        self.c["filters"]["specification"].append(dict(category_id=8, name=G[1], value="pale", canonical_ids=[]))
        self.assertFalse(learned(self.c))

    def test_category_isolation(self):
        self.assertFalse(learned(self.c, general=(9, "surface")))

    def test_no_mutation_or_reuse(self):
        before = deepcopy(self.c)
        out, _ = project(self.c, self.mapping)
        self.assertEqual(self.c, before)
        self.assertEqual(project(out, self.mapping)[0], out)
        self.assertFalse(learned(self.c, n=0))
        with self.assertRaises(TypeError):
            self.mapping[G, "other"] = "plain"

    def test_index_permits_only_recorded_parent_changes(self):
        out, _ = project(self.c, self.mapping)
        prior = self.c["filters"]["specification"]
        rebuild_index(out, prior, self.mapping)
        with self.assertRaises(RuntimeError):
            rebuild_index(out, prior)
        out["products"][0]["specifications"].clear()
        with self.assertRaises(RuntimeError):
            rebuild_index(out, prior, self.mapping)

    def test_dedup_and_order(self):
        self.c["products"][2]["specifications"][0]["values"].append("linen")
        self.c["products"].reverse()
        out, _ = project(self.c, self.mapping)
        self.assertEqual(ids(out, G, "linen"), {0, 1, 2, 3})
        self.assertFalse(ids(out, G, "linen pale"))
        self.assertEqual(ids(out, G, "plain"), {5})



class TitleTests(unittest.TestCase):
    def setUp(self):
        raw, sig = {}, {}
        for i, word in enumerate(("soft", "fine", "wide", "thin")):
            raw[i] = {D: {word + " linen"}, G: {"linen"}}
            sig[i] = dict(known=True, anchor=("unit", i))
        raw[4] = {D: {"thin plain"}, G: {"plain"}}
        sig[4] = dict(known=True, anchor=("unit", 4))

        def rank(field, query, targets):
            if query == "novel":
                return [(.4, "linen"), (.35, "plain")]
            return [(.5, v) for v in targets]

        self.h = Hierarchy(raw, sig, [(D, G)], rank)
        self.trace = dict(method="title_role_abstain", resolution_status="learned_token",
                          role_decision="modifier_role_unconfirmed", global_candidate="linen",
                          detail_field=D, offer_id=4, fragment="novel linen")
        self.record = dict(canonical_id=4, attributes={}, review_pending={})
        self.entry = dict(canonical_id=4, field=G, status="unresolved", offer_evidence=[self.trace])

    def result(self):
        return extend(catalog(), self.h, [self.entry], [self.record])

    def test_compatible_class_only(self):
        out, n = self.result()
        self.assertEqual(n, 1)
        self.assertIn(4, ids(out, G, "linen"))
        self.assertEqual(len(out["products"][4]["specifications"]), 1)

    def test_wrong_earlier_resolution(self):
        self.trace.update(resolution_status="ambiguous_tokens")
        self.assertEqual(self.result()[1], 0)

    def test_wrong_earlier_class(self):
        self.trace.update(global_candidate="plain")
        self.assertEqual(self.result()[1], 0)

    def test_conflicting_tokens(self):
        self.trace.update(fragment="plain linen")
        self.assertEqual(self.result()[1], 0)

    def test_missing_global_support(self):
        self.trace.update(role_decision="base_class_unresolved")
        self.assertEqual(self.result()[1], 0)

    def test_no_override(self):
        self.record["attributes"][G] = {"present": {"plain": []}}
        self.assertEqual(self.result()[1], 0)

    def test_pending(self):
        self.record["review_pending"][G] = ["plain", "linen"]
        self.assertEqual(self.result()[1], 0)

    def test_recovered_trace_is_no_longer_unresolved(self):
        self.result()
        self.assertNotIn("status", self.entry)
        self.assertEqual(self.entry["recovery_method"], "terminal")

    def test_no_glued_suffix(self):
        self.trace.update(fragment="novellinen")
        self.assertEqual(self.result()[1], 0)

    def test_terminal_rejects_mixed_colors(self):
        self.trace.update(fragment="plain linen")
        self.assertEqual(self.result()[1], 0)

    def test_terminal_contradiction(self):
        self.h.rows[D, G] = self.h.rows[D, G] | {(("unit", 20), "novel linen", "plain")}
        self.assertEqual(self.result()[1], 0)

    def test_terminal_no_role(self):
        self.trace.update(role_decision="base_class_unresolved")
        self.assertEqual(self.result()[1], 0)

    def joined(self, word="novellinen", witness="wide novel linen", model="other", reverse=False):
        data = catalog()
        data["products"][4]["identity"] = {"model_candidates": ["target"]}
        data["products"].append(dict(id=9, members=[9], specifications=[],
                                     identity={"model_candidates": [model]}))
        self.trace.update(fragment=word)
        other = dict(self.entry, canonical_id=9, offer_evidence=[
            dict(self.trace, offer_id=9, fragment=witness)])
        entries = [deepcopy(self.entry), other]
        if reverse:
            entries.reverse()
        result, _ = extend(data, self.h, entries, [self.record, dict(self.record, canonical_id=9)])
        return 4 in ids(result, G, "linen")

    def test_joined_with_spaced_witness(self):
        self.assertTrue(self.joined())
        self.assertTrue(self.joined(reverse=True))

    def test_joined_evidence_is_job_local(self):
        self.assertTrue(self.joined())
        self.assertFalse(self.joined(witness="novellinen"))
        self.assertTrue(self.joined(reverse=True))

    def test_joined_rejects_arbitrary_prefix(self):
        self.assertFalse(self.joined(word="otherlinen"))

    def test_joined_rejects_same_model(self):
        self.assertFalse(self.joined(model="target"))

    def test_joined_rejects_contradictory_token(self):
        self.assertFalse(self.joined(word="plainlinen", witness="plain linen"))

    def test_joined_rejects_negation(self):
        self.assertFalse(self.joined(word="notlinen", witness="not linen"))

    def test_joined_rejects_second_split(self):
        self.h.rows[D, G] = self.h.rows[D, G] | {(("unit", 20), "nov ellinen", "linen")}
        self.assertFalse(self.joined())

    def test_joined_rejects_unrelated_words(self):
        self.assertFalse(self.joined(witness="novel wide linen"))

    def test_joined_rejects_self_reinforcement(self):
        self.assertFalse(self.joined(witness="novellinen"))

    def test_joined_explicit_detail_witness(self):
        self.assertTrue(self.joined(word="softlinen", witness="not linen"))

    def test_joined_foreign_witness(self):
        self.h.rows[((9, "finish"), (9, "surface"))] = {(("unit", 29), "novel linen", "linen")}
        self.assertFalse(self.joined(witness="not linen"))

    def test_polarity(self):
        self.trace.update(fragment="not linen")
        self.assertEqual(self.result()[1], 0)


if __name__ == "__main__":
    unittest.main()
