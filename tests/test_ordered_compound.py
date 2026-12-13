"""Ordered compound parsing and conservative legacy matching integration."""

import re
import unittest
from collections import defaultdict
from decimal import Decimal
from functools import partial
from types import SimpleNamespace

from dedup_engine.learning.compound_patterns import compound_equal, numeric_equivalent
from dedup_engine.normalization.ordered_compound import parse_ordered_compound


def kernels():
    return SimpleNamespace(
        stores={0: 1, 1: 2},
        compound_units={},
        compound_rules=set(),
        compound_orientation=defaultdict(set),
        compound_audit={"compound_patterns": {}},
    )


class Tests(unittest.TestCase):
    def test_dynamic_arity(self):
        for n in (2, 3, 4, 5, 64):
            result = parse_ordered_compound(" x ".join(map(str, range(1, n + 1))) + " mm")
            self.assertEqual(result, (tuple(map(Decimal, range(1, n + 1))), "mm"))

    def test_old_grammar(self):
        old = re.compile(r"^(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)(?:\s*([^\W\d_]+))?$")
        for a in ("1", "2.5", "0", "0003"):
            for b in ("2", "3.9", "0"):
                for suffix in ("", " mm", "CM", " g"):
                    raw = a + " x " + b + suffix
                    m = old.fullmatch(raw.strip().lower())
                    expected = (
                        ((Decimal(a), Decimal(b)), m[3]) if Decimal(a) > 0 and Decimal(b) > 0 else None
                    )
                    self.assertEqual(parse_ordered_compound(raw), expected)

    def test_invalid(self):
        for v in (
            None,
            "",
            "1",
            "0x2",
            "1x-2",
            "1x2x0",
            "1x2;3",
            "1mm x 2mm",
            "1x2 3",
            "1x2x",
            "x1x2",
            "1,2x3",
            "1x2 GHz extra",
            "x".join(["1"] * 65),
        ):
            self.assertIsNone(parse_ordered_compound(v), v)

    def test_ordered_exact(self):
        k = kernels()
        eq = partial(compound_equal, k)
        self.assertTrue(eq("f", "1x2x3 mm", "1 x 2 x 3 mm", 0, 1))
        self.assertFalse(eq("f", "1x2x3 mm", "3x2x1 mm", 0, 1))
        self.assertFalse(eq("f", "1x2x3 mm", "1x3x2 mm", 0, 1))
        self.assertFalse(eq("f", "1x2x3 mm", "1x2 mm", 0, 1))
        self.assertFalse(eq("f", "1x2x3 cm", "1x2x3 mm", 0, 1))

    def test_missing_unit_is_arity_scoped(self):
        k = kernels()
        eq = partial(compound_equal, k)
        k.compound_units = {("f", 2): {"mm"}}
        self.assertTrue(eq("f", "1x2 mm", "1x2", 0, 1))
        self.assertFalse(eq("f", "1x2x3 mm", "1x2x3", 0, 1))
        k.compound_units[("f", 3)] = {"mm"}
        self.assertTrue(eq("f", "1x2x3 mm", "1x2x3", 0, 1))
        k.compound_units[("f", 3)].add("cm")
        self.assertFalse(eq("f", "1x2x3 mm", "1x2x3", 0, 1))

    def test_old_reversal_requires_learned_rule(self):
        k = kernels()
        eq = partial(compound_equal, k)
        self.assertFalse(eq("f", "1x2 mm", "2x1 mm", 0, 1))
        k.compound_rules.add(("f", (1, 2), 2))
        self.assertTrue(eq("f", "1x2 mm", "2x1 mm", 0, 1))
        self.assertFalse(eq("f", "1x2x3 mm", "3x2x1 mm", 0, 1))
        k.compound_rules.add(("f", (1, 2), 3))
        self.assertFalse(eq("f", "1x2x3 mm", "3x2x1 mm", 0, 1))

    def test_field_audit_no_new_reversal(self):
        k = kernels()
        eq = partial(numeric_equivalent, k)
        k.compound_audit["compound_patterns"][("f", (1, 2), 2)] = (2, 2)
        self.assertTrue(eq("f", "1x2 mm", "2x1 mm"))
        self.assertFalse(eq("f", "1x2x3 mm", "3x2x1 mm"))
        self.assertFalse(eq("f", "1x2x3 mm", "1x2x3"))
        self.assertTrue(eq("f", "1x2x3 mm", "1 x 2 x 3 mm"))


if __name__ == "__main__":
    unittest.main()
