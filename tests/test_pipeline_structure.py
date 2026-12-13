"""Keep inference importable and state local to a single job."""

import ast
from pathlib import Path

import pytest

from dedup_engine.core.job_context import JobContext, PipelineOptions
from dedup_engine.core.pipeline import run_pipeline


def test_engine_has_no_dynamic_source_execution_or_global_rebinding():
    root = Path(__file__).resolve().parents[1] / "src/dedup_engine"
    assert not (root / "core/legacy_pipeline.py").exists()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            assert not isinstance(node, ast.Global), path
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"exec", "globals", "locals"}, path
            if isinstance(node, ast.Attribute):
                assert node.attr != "_getframe", path
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("experiments"), path


def test_context_releases_job_state_on_error_and_success():
    with pytest.raises(RuntimeError, match="failure"):
        with JobContext([], None, None) as first:
            first.parsed_units["sample"] = object()
            first.evidence["v14_variant"] = {"temporary": True}
            raise RuntimeError("failure")
    assert not vars(first)
    with JobContext([], None, None) as second:
        assert not second.parsed_units and second.variant_state is None
        assert not second.results and not second.stage_metrics
    assert not vars(second)
    with pytest.raises(RuntimeError, match="fresh"):
        run_pipeline(second)


def test_invalid_options_fail_before_learning():
    with pytest.raises(ValueError):
        PipelineOptions(variant_second_pass=True)
    with pytest.raises(ValueError):
        PipelineOptions(restore_historical_numeric=True)
