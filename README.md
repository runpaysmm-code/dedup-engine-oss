# Dedup Engine

Modular product deduplication and catalog normalization engine in Python.

## Overview

`dedup-engine` organizes product normalization, attribute/identity extraction, blocking, candidate comparison, canonical grouping, and catalog projection into self-contained modules under `src/dedup_engine/`:

- `src/dedup_engine/config/` — global normalization constants, matching thresholds, and runtime profiles.
- `src/dedup_engine/normalization/` — text hygiene, numeric/unit parsing, and value normalization.
- `src/dedup_engine/learning/` — per-run RAM learning for filter equivalence, units, patterns, and variants.
- `src/dedup_engine/extraction/` — tokenization, title matching/recovery, and identity extraction.
- `src/dedup_engine/matching/` — blocking, embeddings, pair scoring, guards, and variant resolution.
- `src/dedup_engine/canonical/` — Union-Find grouping and canonical consolidation.
- `src/dedup_engine/catalog/` — filter/facet assembly and public catalog projection.
- `src/dedup_engine/core/` — `JobContext`, stage state, and pipeline orchestration (`run_pipeline`).
- `src/dedup_engine/diagnostics/` — diagnostic reporting helpers.

## Project Layout

```text
.
├── LICENSE
├── README.md
├── .gitignore
├── pytest.ini
├── src/
│   └── dedup_engine/
├── tests/
└── tools/
    └── audit_active_engine.py
```

## License

This project is licensed under the [MIT License](LICENSE). External embedding models or third-party datasets (if supplied by the caller) are governed by their respective licenses and terms.
