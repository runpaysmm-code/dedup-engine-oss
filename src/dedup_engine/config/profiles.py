"""Named runtime feature policies; independent of data and learned state."""
from types import MappingProxyType

REFERENCE_FEATURES = (
    "evidence_title", "compound_preservation", "compound_formatter",
    "canonical_review", "identity_review", "title_tie_break",
)
PRE_T65_FEATURES = (
    "historical_variant_restore", "historical_family_review",
    "independent_global_recovery", "adaptive_brand_cascade", "exact_family_value_recovery", "qualified_value_recovery", "corroborated_value_recovery", "url_value_alias_recovery", "explicit_facet_recovery", "grid_extent_recovery", "cross_product_consensus_recovery",
)
INTEGRATED_FEATURES = (
    "variant_competitor_contrast", "variant_second_pass", "general_projection",
)
CANDIDATE_FEATURES = PRE_T65_FEATURES + INTEGRATED_FEATURES
RESEARCH_FEATURES = (
    "historical_description_restore", "historical_numeric_restore", "extended_global_recovery",
)
FEATURE_FLAGS = REFERENCE_FEATURES + CANDIDATE_FEATURES + RESEARCH_FEATURES + (
    "unknown_brand_fallback",
)
PROFILES = MappingProxyType({
    "validation": (),
    "consolidated-reference": REFERENCE_FEATURES,
    "consolidated-pre-t65": REFERENCE_FEATURES + PRE_T65_FEATURES,
    "consolidated": REFERENCE_FEATURES + CANDIDATE_FEATURES,
})


def apply_profile(args):
    """Resolve profile defaults before checking dependencies."""
    for flag in PROFILES[args.profile]:
        setattr(args, flag, True)
    return args


def enabled_features(args):
    """Record effective flags, not only the requested profile name."""
    return {flag: bool(getattr(args, flag)) for flag in FEATURE_FLAGS}
