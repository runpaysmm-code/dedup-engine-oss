"""Unit tests for runtime feature profiles without external runner dependencies."""

from types import SimpleNamespace
import unittest

from dedup_engine.config.profiles import (
    CANDIDATE_FEATURES,
    FEATURE_FLAGS,
    INTEGRATED_FEATURES,
    PRE_T65_FEATURES,
    PROFILES,
    REFERENCE_FEATURES,
    RESEARCH_FEATURES,
    apply_profile,
    enabled_features,
)


def _make_args(profile="validation", **overrides):
    data = {flag: False for flag in FEATURE_FLAGS}
    data["profile"] = profile
    data.update(overrides)
    return SimpleNamespace(**data)


class ProfileTests(unittest.TestCase):
    def test_consolidated_enables_reference_and_candidate_features_only(self):
        current = apply_profile(_make_args("consolidated"))
        features = enabled_features(current)
        for flag in REFERENCE_FEATURES + CANDIDATE_FEATURES:
            self.assertTrue(features[flag], flag)
        for flag in RESEARCH_FEATURES:
            self.assertFalse(features[flag], flag)

    def test_pre_t65_to_consolidated_delta(self):
        old = apply_profile(_make_args("consolidated-pre-t65"))
        new = apply_profile(_make_args("consolidated"))
        changed = {
            k for k, v in enabled_features(new).items() if getattr(old, k) != v
        }
        self.assertEqual(changed, set(INTEGRATED_FEATURES))

    def test_reference_and_validation_stay_separate(self):
        validation = apply_profile(_make_args("validation"))
        self.assertFalse(any(enabled_features(validation).values()))

        reference = apply_profile(_make_args("consolidated-reference"))
        self.assertTrue(reference.evidence_title and reference.identity_review)
        self.assertFalse(
            any(getattr(reference, f) for f in CANDIDATE_FEATURES)
        )

    def test_research_flags_are_explicit_only(self):
        for flag in RESEARCH_FEATURES:
            args = apply_profile(_make_args("consolidated", **{flag: True}))
            self.assertTrue(getattr(args, flag))

    def test_profiles_are_immutable_and_do_not_leak_state(self):
        with self.assertRaises(TypeError):
            PROFILES["custom"] = ()
        before = enabled_features(apply_profile(_make_args("consolidated-reference")))
        apply_profile(_make_args("consolidated", historical_description_restore=True))
        after = enabled_features(apply_profile(_make_args("consolidated-reference")))
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
