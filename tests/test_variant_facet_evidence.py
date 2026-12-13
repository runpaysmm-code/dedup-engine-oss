import unittest
from dedup_engine.learning.variant_facet_evidence import VariantFacetEvidence

D,G=(1,"detail"),(1,"global")

class VariantFacetEvidenceTests(unittest.TestCase):
    def test_pair_scoped_proposal_not_merge(self):
        raw={0:{},1:{D:{"graph"},G:{"gray"}},2:{D:{"white"},G:{"white"}}}
        stores={0:1,1:2,2:2}
        categories={i:1 for i in raw}
        ev={"kind":"variant_recovery","pair":(0,1),"source":0,"target":1,"fragment":"graph","resolved_fields":(D,G),"proposals":{D:"graph",G:"gray"}}
        def infer(events):
            return VariantFacetEvidence(events,raw,categories,stores,{(D,G)}).propose(0,D,G,"graph")
        self.assertEqual(infer([ev]),"gray")
        self.assertIsNone(infer([dict(ev,kind="competitor_review")]))
        self.assertIsNone(infer([dict(ev,proposals={G:"gray"})]))
        self.assertIsNone(infer([dict(ev,proposals={D:"graph",G:"white"})]))
        self.assertIsNone(infer([ev,dict(ev,pair=(0,2),target=2,proposals={D:"white",G:"white"})]))
        self.assertIsNone(infer([dict(ev,fragment="not graph")]))
        self.assertIsNone(infer([dict(ev,resolved_fields=(D,))]))
        self.assertIsNone(infer([dict(ev,fragment="white")]))
        raw[0][G]={"white"}
        self.assertIsNone(infer([ev]))
