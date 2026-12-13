"""Per-run ownership of input, derived evidence and optional reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PipelineOptions:
    restore_historical_variants: bool = False
    restore_variant_competitor_contrast: bool = False
    variant_second_pass: bool = False
    restore_historical_descriptions: bool = False
    restore_historical_numeric: bool = False
    descriptive_title_gate: bool = False
    value_equivalence_mode: str = "legacy"
    unmatched_reports: bool = True
    trace_titles: bool = False
    mode: str = "baseline"

    def __post_init__(self):
        if self.value_equivalence_mode not in ("legacy", "strict", "evidence"):
            raise ValueError("Unknown value equivalence mode")
        if self.variant_second_pass and not self.restore_variant_competitor_contrast:
            raise ValueError("Second pass requires competitor contrast")
        if self.mode not in ("baseline", "v14", "ablation"):
            raise ValueError("Unknown pipeline mode")
        if self.restore_historical_numeric and not self.restore_historical_descriptions:
            raise ValueError("Numeric restoration requires descriptions")
        if (
            self.restore_variant_competitor_contrast
            or self.variant_second_pass
            or self.restore_historical_descriptions
        ) and not self.restore_historical_variants:
            raise ValueError("Variant restoration is required")


@dataclass(eq=False, repr=False)
class JobContext:
    """Single use. Keep the model caller-owned and all learned state job-local."""

    products: list
    model: Any
    ureg: Any
    options: PipelineOptions = field(default_factory=PipelineOptions)
    report_dir: Path | None = None
    stage_metrics: dict = field(default_factory=dict, init=False)
    parsed_units: dict = field(default_factory=dict, init=False)
    results: dict = field(default_factory=dict, init=False)
    evidence: dict = field(default_factory=dict, init=False)
    started: bool = field(default=False, init=False)

    @property
    def variant_state(self):
        return self.evidence.get("v14_variant")

    def rank_values(self, field, fragment, targets):
        from dedup_engine.matching.variant_resolution import rank_values

        return rank_values(self, field, fragment, targets)

    def segment_fragment(self, field, fragment):
        from dedup_engine.extraction.segmentation import segment_fragment

        return segment_fragment(self, field, fragment)

    def __enter__(self):
        if self.started or not vars(self):
            raise RuntimeError("Use a fresh JobContext for each run")
        return self

    def __exit__(self, *_):
        vars(self).clear()
