"""Unified current-job public specification, compound and review projection.

All physical evidence is extracted once, scoped to this call and discarded.
No learned data is returned or reused by matching or another job.
"""
from dedup_engine.catalog.specification_facets import project_specifications
from dedup_engine.catalog.compound_preservation import preserve
from dedup_engine.catalog.compound_formatter import display_labels, restored_keys
from dedup_engine.catalog.canonical_review import _project_review
from dedup_engine.learning.component_evidence import extract
from dedup_engine.learning.component_mapping import discover


def project_final_catalog(public, canonical_records, products, multi_filters, name_members,
                          pair_results, *, boolean_true, compound_preservation=False,
                          compound_formatter=False, canonical_review=False, title_support=None,
                          explicit_facet_recovery=False, grid_extent_recovery=False):
    if compound_formatter and not compound_preservation:
        raise ValueError("Compound formatting requires preservation")
    public, decisions = project_specifications(public, canonical_records, multi_filters,
        name_members, products, boolean_true=boolean_true)
    diagnostics = {"specification_decisions": decisions}
    labels = {}
    if not (compound_preservation or canonical_review or explicit_facet_recovery or grid_extent_recovery):
        return public, diagnostics, labels
    evidence, _ = extract(products)
    relations, _ = discover(evidence)
    if compound_preservation:
        before = public
        public, counts = preserve(public, canonical_records, products, name_members, evidence, relations)
        diagnostics["compound_preservation"] = counts
        if compound_formatter:
            keys = restored_keys(before, public)
            for locale in ("ro", "en"):
                labels[locale], counts = display_labels(public, keys, locale=locale)
                diagnostics[f"compound_formatter_{locale}"] = counts
    if canonical_review:
        public, counts = _project_review(public, canonical_records, products, multi_filters,
            name_members, pair_results, boolean_true=boolean_true, evidence=evidence, relations=relations,
            title_support=title_support)
        diagnostics["canonical_review"] = counts
    if explicit_facet_recovery:
        from dedup_engine.catalog.explicit_facet_recovery import recover
        public, counts, events = recover(public,canonical_records,products,multi_filters,name_members)
        diagnostics["explicit_facet_recovery"] = counts
        diagnostics["explicit_facet_events"] = events
    if grid_extent_recovery:
        from dedup_engine.catalog.grid_extent_recovery import recover as recover_grid
        public, grid_report = recover_grid(public,canonical_records,products,multi_filters,name_members)
        diagnostics["grid_extent_recovery"] = {
            "role_witnesses": grid_report["role_witnesses"],
            "orders": grid_report["orders"],
            "memberships": len(grid_report["candidate_grid_shapes"]),
        }
        diagnostics["grid_extent_events"] = grid_report["candidate_grid_shapes"]
    return public, diagnostics, labels
