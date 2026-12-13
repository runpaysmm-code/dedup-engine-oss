"""Reject external identity injection and retain current-job learning."""
import inspect
import unittest
import copy
from dedup_engine.catalog.run_local import build_public_catalog
from dedup_engine.catalog.enrichment import enrich_catalog
from dedup_engine.extraction.identity.v2 import EngineV2, AttributeDiscovery, scan
from dedup_engine.extraction.identity.v22 import EngineV22
from dedup_engine.extraction.identity.brand_first import BrandFirstEngine
from dedup_engine.extraction.identity.brand_validated import BrandValidatedEngine
from dedup_engine.extraction.identity.brand_detection import BrandDetector
from dedup_engine.extraction.identity.brand_validation import ValidatedDetector
from dedup_engine.extraction.identity.unified import UnifiedEngine
from dedup_engine.extraction.identity.specification_learning import SpecificationSnapshot

ENGINES = (EngineV2, EngineV22, BrandFirstEngine, BrandValidatedEngine,
           BrandDetector, ValidatedDetector, UnifiedEngine)

class ExternalIdentityTests(unittest.TestCase):
    def test_no_registry_or_approved_reference(self):
        for factory in (*ENGINES, AttributeDiscovery, SpecificationSnapshot, enrich_catalog, scan):
            for key in ("registry", "approved_reference"):
                self.assertNotIn(key, inspect.signature(factory).parameters)
        for factory in ENGINES:
            with self.subTest(factory=factory.__name__):
                with self.assertRaises(TypeError):
                    factory([], [], registry={"alias": "foreign"})
                with self.assertRaises(TypeError):
                    factory([], [], approved_reference=True)
                with self.assertRaises(TypeError):
                    factory([], [], {"alias": "foreign"})
        with self.assertRaises(TypeError):
            enrich_catalog([], [], registry={"alias": "foreign"})
        with self.assertRaises(TypeError):
            build_public_catalog([], [], registry={"alias": "foreign"})
        with self.assertRaises(TypeError):
            scan({"attrs": {}}, "brand", {"alias": "foreign"})

    def test_current_job_evidence_survives(self):
        # Invented fixtures are test-only; no names are added to runtime.
        rows = [
            {"id": i, "category": 1, "store": s, "title": f"{p} {b} {m}",
             "attrs": {"Brand": b, "Model": m}}
            for i, (s,p,b,m) in enumerate(
                (s,p,b,m) for s,p in ((1,"item"),(2,"article"))
                for b in ("Arven","Beral") for m in ("R12","R15"))
        ]
        original = copy.deepcopy(rows)
        for factory in (EngineV2, EngineV22, BrandFirstEngine, BrandValidatedEngine):
            engine = factory(rows, rows)
            a = [engine.extract(row) for row in rows]
            self.assertTrue(all(x["brand"] and x["model"] for x in a))
            target = {"id":99,"category":1,"store":1,"title":"item Arven R99","attrs":{}}
            empty = factory([], [])
            self.assertIsNone(empty.extract(target)["brand"])
            self.assertEqual([factory(rows, rows).extract(row) for row in rows], a)
        self.assertEqual(rows,original)

if __name__ == "__main__":
    unittest.main()
