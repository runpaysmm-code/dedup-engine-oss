"""Job namespace lifetime and failure isolation; no catalog or model required."""
import gc
import unittest
import weakref
from dedup_engine.core.job_scope import isolated_namespace


class JobScopeTests(unittest.TestCase):
    def test_success(self):
        original = {"seed": 1}
        with isolated_namespace(original) as ns:
            exec("def learned(): return seed", ns)
            ref = weakref.ref(ns["learned"])
            ns["seed"] = 2
            self.assertEqual(ns["learned"](), 2)
        self.assertEqual(ns, {})
        self.assertEqual(original, {"seed": 1})
        gc.collect()
        self.assertIsNone(ref())

    def test_failure_and_next_job(self):
        with self.assertRaises(RuntimeError):
            with isolated_namespace({"seed": 1}) as first:
                exec("from functools import lru_cache\n@lru_cache(None)\ndef learned(): return seed", first)
                self.assertEqual(first["learned"](), 1)
                ref = weakref.ref(first["learned"])
                raise RuntimeError("injected failure")
        self.assertEqual(first, {})
        gc.collect()
        self.assertIsNone(ref())
        with isolated_namespace({"seed": 2}) as second:
            self.assertNotIn("learned", second)
            exec("def learned(): return seed", second)
            self.assertEqual(second["learned"](), 2)
        self.assertEqual(second, {})


if __name__ == "__main__":
    unittest.main()
