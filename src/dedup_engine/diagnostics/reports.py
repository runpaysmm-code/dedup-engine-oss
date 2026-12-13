"""Reports."""

from __future__ import annotations

from pprint import pformat

from dedup_engine.canonical.group_membership import group_pairs
from dedup_engine.config.matching import BLOCKING_MODE
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.unmatched import unmatched_report


def save_blocking_report(ctx: JobContext, result):
    out = ctx.report_dir / "dedup_blocking_audit.txt"
    out.parent.mkdir(exist_ok=True, parents=True)
    rows = ["CANDIDATE BLOCKING AUDIT", pformat(ctx.blocking_audit, width=120)]
    for section in ("normalized_added", "normalized_removed"):
        rows.append("\n" + section.upper())
        for pair in ctx.blocking_audit[section]:
            a, b = pair
            rows.append(
                repr(
                    {
                        "pair": pair,
                        "titles": [ctx.products[a]["title"], ctx.products[b]["title"]],
                        "base_evidence": ctx.blocking_runs["base"]["simple_pair_evidence"].get(pair),
                        "normalized_evidence": ctx.blocking_runs["normalized"][
                            "simple_pair_evidence"
                        ].get(pair),
                        "selected_mode_result": result["pair_results"].get(pair),
                    }
                )
            )
    out.write_text("\n".join(rows), encoding="utf-8")


def save_reports(ctx: JobContext, baseline, final):
    out = ctx.report_dir
    out.mkdir(exist_ok=True, parents=True)
    lines = [
        "DEDUP ENGINE",
        f"MODE: {ctx.options.mode}",
        f"BLOCKING MODE: {BLOCKING_MODE}",
        f"Blocking counts: { {k: ctx.blocking_audit[k] for k in ('base_pairs', 'normalized_pairs', 'combined_pairs')}!r}",
        f"Products: {len(ctx.products)}",
        f"Candidate pairs: {len(ctx.simple_candidate_pairs)}",
        f"Learned partitions: {ctx.original_partitions!r}",
        f"Learned filters: {ctx.final_plan!r}",
        f"Unit rules: {ctx.unit_rules!r}",
    ]
    base_pairs = group_pairs(baseline)
    for label, result in ctx.stage_metrics.items():
        current = result["pairs"]
        lines.extend(
            [
                f"\nSTAGE: {label}",
                repr(dict(result["stats"])),
                repr(result["statuses"]),
                f"Merged pairs: {sorted(current)!r}",
                f"Added vs baseline: {sorted(current - base_pairs)!r}",
                f"Lost vs baseline: {sorted(base_pairs - current)!r}",
            ]
        )
    lines.extend(
        [
            "\nUNIT CORRECTIONS",
            pformat(dict(ctx.unit_corrections)),
            "\nUNRESOLVED UNITS",
            pformat(dict(ctx.unresolved_units)),
            "\nUNIT AUDIT",
            pformat(ctx.unit_audit),
            "\nFILTER AUDIT",
            pformat(ctx.equivalence_audit),
            "\nV14 EVENTS",
            pformat(dict(ctx.hierarchy_events)),
            "\nHIERARCHY PROPOSALS",
            pformat(dict(ctx.hierarchy_exports)),
        ]
    )
    report = out / "dedup_engine_results.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    if ctx.options.unmatched_reports:
        summary, details = unmatched_report(ctx, final)
        for filename, content in (
            ("dedup_unmatched_summary.txt", summary),
            ("dedup_unmatched_full.txt", details),
        ):
            p = out / filename
            p.write_text("\n".join(content), encoding="utf-8")
