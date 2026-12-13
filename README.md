# Dedup Engine

Adaptive product deduplication and catalog normalization engine in Python.

## Overview

`dedup-engine` separates product normalization, run-local adaptive learning, attribute and identity extraction, blocking, semantic/structured matching, canonical grouping, and public catalog projection into self-contained modules under `src/dedup_engine/`:

- `src/dedup_engine/config/` — global normalization constants, matching thresholds, and runtime feature profiles.
- `src/dedup_engine/normalization/` — text hygiene, physical unit parsing (`pint`), and value normalization.
- `src/dedup_engine/learning/` — per-run, in-memory learning for filter equivalence, unit anomalies, patterns, and variants.
- `src/dedup_engine/extraction/` — tokenization, title matching/recovery, and brand/model identity extraction.
- `src/dedup_engine/matching/` — candidate blocking, embedding caching, pair scoring, conflict guards, and variant resolution.
- `src/dedup_engine/canonical/` — Union-Find grouping and canonical consolidation.
- `src/dedup_engine/catalog/` — specification facet assembly and public catalog projection.
- `src/dedup_engine/core/` — single-use `JobContext`, stage state, and pipeline orchestration (`run_pipeline`).
- `src/dedup_engine/diagnostics/` — optional reporting helpers.

All learned state is scoped to a single `JobContext` in RAM and cleared automatically on exit.

## Requirements

- Python 3.10+
- Core dependencies: `numpy`, `pint`
- Optional embedding stack: `torch`, `transformers`, `sentence-transformers` (or any caller-supplied encoder exposing `encode_document(texts, ...)`)

## Installation

Install the core package in editable mode:

```bash
pip install -e .
```

Include development test tools:

```bash
pip install -e ".[dev]"
```

Include optional semantic embedding dependencies:

```bash
pip install -e ".[embeddings]"
```

## Quick Example

Each run uses a fresh `JobContext` and a caller-supplied embedding encoder with an `encode_document` method:

```python
import pint
from sentence_transformers import SentenceTransformer

from dedup_engine.core.job_context import JobContext, PipelineOptions
from dedup_engine.core.pipeline import run_pipeline

products = [
    {
        "title": "Acme Phone X10 128 GB Black",
        "category_id": 1,
        "store_id": 1,
        "specifications": {"Model": "X10", "Storage": "128 GB", "Color": "Black"},
    },
    {
        "title": "Smartphone Acme X10 128GB Black",
        "category_id": 1,
        "store_id": 2,
        "specifications": {"Model": "X10", "Memory": "128 GB", "Color": "Black"},
    },
]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
ureg = pint.UnitRegistry(case_sensitive=True)

with JobContext(products, model, ureg, options=PipelineOptions()) as job:
    result = run_pipeline(job)
    canonical_products = result["canonical_products"]
    print(f"Canonical groups: {len(canonical_products)}")
```

## Running Tests & Static Audit

Run the CPU unit test suite:

```bash
pytest
```

Run the static source inventory check on `src/dedup_engine/`:

```bash
python tools/audit_active_engine.py --output audit.json
```

## Project Layout

```text
.
├── LICENSE
├── README.md
├── pyproject.toml
├── pytest.ini
├── .gitignore
├── src/
│   └── dedup_engine/
├── tests/
└── tools/
    └── audit_active_engine.py
```

## License

This project is licensed under the [MIT License](LICENSE). External embedding models or third-party datasets supplied by the caller are governed by their respective licenses and terms.
