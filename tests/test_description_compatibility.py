"""Controls for historical description compatibility restoration."""
import unittest
from dedup_engine.matching.description_compatibility import description_relation, build_normalizer, preserve_prior_hard_conflict, build_pair_postprocessor
from dedup_engine.learning.description_compatibility import learn_relations, DescriptionRelation


def rank(f, q, targets):
    return [(0.95, t, q) for t in sorted(targets)]


class DescriptionCompatibilityTests(unittest.TestCase):
    def test_containment_and_numeric_protection(self):
        f = (1, "technology")
        self.assertEqual(description_relation(f, "alpha beta", "alpha beta plus", set(), rank, .84)["relation"], "contained_description")
        self.assertIsNone(description_relation(f, "alpha 1", "alpha 2", {"alpha"}, rank, .84))
        self.assertIsNone(description_relation(f, "alpha beta", "not alpha beta", {"alpha"}, rank, .84))

    def test_component_requires_standalone(self):
        f = (1, "technology")
        self.assertIsNone(description_relation(f, "alpha beta", "alpha gamma", set(), rank, .84))
        self.assertEqual(description_relation(f, "alpha beta", "alpha gamma", {"alpha"}, rank, .84)["relation"], "shared_standalone_component")

    def test_duplicate_audit_rows_do_not_block_unique_relation(self):
        f, g = (1, "technology"), (1, "type")
        row = dict(filters=(f,g), target=f, source=g, strict_approved=False,
                   name_similarity=.95, compared_pairs=5, exact=4, equivalent=0,
                   families=[("a",),("b",),("c",)], distinct_values=["x","y","z"],
                   different=[(0,1,["alpha beta"],["alpha beta plus"],"different")])
        relations, diagnostics = learn_relations([], [row,row], {0:{"anchor":("a",)}}, [], rank,
            name_threshold=.8, value_threshold=.84, agreement=.9, min_families=3)
        self.assertEqual(len(relations), 1)
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(relations[0].compatible, 5)

    def test_previous_numeric_veto_is_preserved(self):
        previous = {"status": "hard_conflict", "hard": [("numeric", "a", "b", "conflict")]}
        candidate = {"status": "insufficient_idf", "hard": [], "score": 3.}
        final = preserve_prior_hard_conflict(candidate, previous)
        self.assertEqual(final["status"], "hard_conflict")
        self.assertEqual(final["hard"], previous["hard"])
        self.assertEqual(candidate["hard"], [])
        self.assertIs(preserve_prior_hard_conflict(candidate, None), candidate)

    def test_only_soft_penalty_is_neutralized(self):
        f,g = (1,"technology"),(1,"type")
        normalize, events = build_normalizer([DescriptionRelation(f,g,frozenset(),5,5,3)], rank,.84,lambda *args:None)
        r = {"hard": [], "soft": [(f,"alpha beta","alpha beta plus",2.)], "penalty":2.}
        normalize(r,0,1)
        self.assertEqual(r["penalty"],0.)
        self.assertEqual(len(events),1)
        hard = {"hard":[("conflict",)],"soft":[(f,"alpha beta","alpha beta plus",2.)],"penalty":2.}
        normalize(hard,0,1)
        self.assertEqual(hard["penalty"],2.)

    def test_pair_scope_no_alias_or_raw_mutation(self):
        f,g=(1,"technology"),(1,"type")
        raw={0:{f:{"alpha beta"}},1:{g:{"alpha beta plus"}}}
        sig={i:{"known":True,"anchor":("family",)} for i in raw}
        idf={(f,"alpha beta"):2.,(g,"alpha beta plus"):1.5}
        post,events=build_pair_postprocessor([DescriptionRelation(f,g,frozenset(),5,5,3)],
                                            raw,sig,idf,rank,.84,3.)
        result=dict(status="eligible",hard=[],soft=[],matched=[],positive=10.,penalty=1.,score=9.,ratio=10/11)
        new=post(0,1,result)
        self.assertEqual(new["score"],10.5)
        self.assertEqual(new["matched"],[])
        self.assertEqual(result["score"],9.)
        self.assertEqual(raw,{0:{f:{"alpha beta"}},1:{g:{"alpha beta plus"}}})
        self.assertEqual(len(events),1)
        self.assertEqual(post(1,0,result)["score"],10.5)
        self.assertEqual(len(events),1)
        for status in ("hard_conflict","variant_unresolved","insufficient_idf"):
            bad=dict(result,status=status)
            self.assertIs(post(0,1,bad),bad)
        unknown=dict(result,variant_unknown=[("unknown",)])
        self.assertIs(post(0,1,unknown),unknown)
        duplicate=dict(result,matched=[(f,["alpha beta"],2.)])
        self.assertIs(post(0,1,duplicate),duplicate)
        soft=dict(result,soft=[(g,"a","b",1.)])
        self.assertIs(post(0,1,soft),soft)
        raw[0][g]={"alpha gamma"}
        self.assertIs(post(0,1,result),result)

    def test_shared_component_and_unknown_family_abstain(self):
        f,g=(1,"technology"),(1,"type")
        raw={0:{f:{"alpha beta"}},1:{g:{"alpha gamma"}}}
        sig={i:{"known":True,"anchor":("family",)} for i in raw}
        idf={(f,"alpha beta"):2.,(g,"alpha gamma"):2.}
        post,events=build_pair_postprocessor([DescriptionRelation(f,g,frozenset({"alpha"}),5,5,3)],
                                            raw,sig,idf,rank,.84,3.)
        result=dict(status="eligible",hard=[],soft=[],matched=[],positive=10.,penalty=0.,score=10.,ratio=1.)
        self.assertIs(post(0,1,result),result)
        self.assertEqual(events,{})
        raw[1][g]={"alpha beta"}
        idf[g,"alpha beta"]=2.
        sig[1]["known"]=False
        self.assertIs(post(0,1,result),result)


if __name__ == "__main__":
    unittest.main()
