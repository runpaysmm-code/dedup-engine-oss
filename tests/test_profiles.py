"""CPU regression of the actual runner's CLI, without CUDA or model loading."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "validation_runner", ROOT / "runners/colab/run_validation.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

from dedup_engine.config.profiles import enabled_features, CANDIDATE_FEATURES, RESEARCH_FEATURES


class ProfileTests(unittest.TestCase):
    def args(self, *flags):
        return runner.parse_args(["--output", "unused", "--commit", "cpu-test", *flags])

    def test_consolidated_matches_explicit_accepted_features(self):
        current = self.args("--profile", "consolidated")
        reference = self.args("--profile", "consolidated-reference",
                              "--historical-variant-restore", "--historical-family-review",
                              "--independent-global-recovery", "--adaptive-brand-cascade", "--exact-family-value-recovery", "--qualified-value-recovery", "--corroborated-value-recovery", "--url-value-alias-recovery", "--explicit-facet-recovery", "--grid-extent-recovery", "--cross-product-consensus-recovery",
                              "--variant-competitor-contrast", "--variant-second-pass", "--general-projection")
        self.assertEqual(enabled_features(current), enabled_features(reference))
        self.assertTrue(current.explicit_facet_recovery)
        self.assertTrue(current.grid_extent_recovery)
        self.assertTrue(current.cross_product_consensus_recovery)
        self.assertTrue(enabled_features(current)["explicit_facet_recovery"])
        for flag in CANDIDATE_FEATURES:
            self.assertTrue(getattr(current, flag))
        for flag in RESEARCH_FEATURES:
            self.assertFalse(getattr(current, flag))

    def test_rollout_and_dependencies(self):
        old = self.args("--profile", "consolidated-pre-t65")
        new = self.args("--profile", "consolidated")
        changed = {k for k, v in enabled_features(new).items() if getattr(old, k) != v}
        self.assertEqual(changed, {"variant_competitor_contrast", "variant_second_pass", "general_projection"})
        for flag in changed:
            with self.assertRaises(SystemExit):
                self.args("--" + flag.replace("_", "-"))

    def test_reference_and_validation_stay_separate(self):
        reference = self.args("--profile", "consolidated-reference")
        self.assertTrue(reference.evidence_title and reference.identity_review)
        self.assertFalse(any(getattr(reference, f) for f in CANDIDATE_FEATURES))
        self.assertFalse(any(enabled_features(self.args()).values()))

    def test_research_flags_explicit_only(self):
        self.assertTrue(self.args("--profile", "consolidated",
                                  "--historical-description-restore").historical_description_restore)
        self.assertTrue(self.args("--profile", "consolidated", "--extended-global-recovery").extended_global_recovery)
        self.assertTrue(self.args("--profile", "consolidated", "--url-value-alias-recovery").url_value_alias_recovery)
        with self.assertRaises(SystemExit):
            self.args("--profile", "consolidated", "--historical-numeric-restore")

    def test_invalid_historical_variant_and_dependencies(self):
        for flags in (
            ["--profile", "consolidated", "--variants", "original", "modular"],
            ["--historical-family-review"], ["--independent-global-recovery"], ["--extended-global-recovery"], ["--exact-family-value-recovery"], ["--qualified-value-recovery"], ["--corroborated-value-recovery"], ["--url-value-alias-recovery"],
            ["--adaptive-brand-cascade"], ["--historical-description-restore"], ["--explicit-facet-recovery"], ["--grid-extent-recovery"], ["--cross-product-consensus-recovery"],
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.args(*flags)

    def test_no_feature_state_leaks_between_calls(self):
        before = enabled_features(self.args("--profile", "consolidated-reference"))
        self.args("--profile", "consolidated", "--historical-description-restore")
        self.assertEqual(before, enabled_features(self.args("--profile", "consolidated-reference")))


if __name__ == "__main__":
    unittest.main()
