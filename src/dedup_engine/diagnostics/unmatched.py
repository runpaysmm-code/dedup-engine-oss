"""Unmatched."""

from __future__ import annotations

from collections import Counter, defaultdict
from pprint import pformat

from dedup_engine.canonical.group_membership import group_pairs
from dedup_engine.config.matching import V13_REVIEW_STATUSES, V13_TARGET_STORE
from dedup_engine.core.job_context import JobContext


def audit_snapshot(ctx: JobContext):
    attributes = defaultdict(lambda: defaultdict(list))
    for record in ctx.records:
        attributes[record["pid"]][record["filter"]].append(
            {
                "name": record["name"],
                "raw_name": record.get("raw_name"),
                "raw_value": record.get("raw_value"),
                "normalized": record["value"],
            }
        )
    return {
        "attributes": dict(attributes),
        "titles": {pid: product["title"] for pid, product in enumerate(ctx.products)},
        "stores": {pid: str(ctx.stores[pid]) for pid in range(len(ctx.products))},
        "categories": {pid: ctx.categories[pid] for pid in range(len(ctx.products))},
    }


def explain_status(entry):
    status = entry.get("status", "unknown")
    explanations = {
        "hard_conflict": "Explicit conflict detected by matching engine.",
        "variant_unresolved": "Required variant evidence is missing or uncertain.",
        "variant_contrast_review": "Learned variant contrast prevented merging.",
        "model_review": "Dynamic Model Contrast detected different or uncertain models.",
        "coverage_review": "Attribute Coverage prevented eligibility.",
        "insufficient_idf": "Insufficient IDF matching evidence.",
        "excessive_conflicts": "Match ratio or conflict tolerance was insufficient.",
        "eligible": "Pair passed comparison; final ranking and group acceptance still required.",
    }
    return explanations.get(status, f"Engine status: {status}")


def unmatched_report(ctx: JobContext, label):
    result = ctx.results[label]
    snapshot = audit_snapshot(ctx)
    titles = snapshot["titles"]
    stores_map = snapshot["stores"]
    categories_map = snapshot["categories"]
    attributes = snapshot["attributes"]
    pair_results = result["pair_results"]
    approved = group_pairs(result)
    target_products = {
        pid for pid, store in stores_map.items() if V13_TARGET_STORE is None or store == V13_TARGET_STORE
    }
    cross_store_merged = set()
    for a, b in approved:
        if stores_map[a] == stores_map[b]:
            continue
        if a in target_products:
            cross_store_merged.add(a)
        if b in target_products:
            cross_store_merged.add(b)
    unmatched = target_products - cross_store_merged
    events_by_pair = defaultdict(list)
    for section, entries in ctx.evidence["events"].items():
        for item in entries:
            if not isinstance(item, dict):
                continue
            pair = item.get("pair")
            if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
                continue
            events_by_pair[tuple(sorted(pair))].append((section, item))
    neighbors = defaultdict(list)
    for pair, entry in pair_results.items():
        a, b = pair
        if stores_map[a] == stores_map[b]:
            continue
        neighbors[a].append((b, pair, entry))
        neighbors[b].append((a, pair, entry))
    summary_lines = []
    detail_lines = []

    def summary(*args):
        summary_lines.append(" ".join(map(str, args)))

    def detail(*args):
        detail_lines.append(" ".join(map(str, args)))

    for out in (summary, detail):
        out("EXPERIMENT:", label)
        out("TARGET STORE:", V13_TARGET_STORE)
        out("PRODUCTS:", len(target_products))
        out("CROSS-STORE MERGED:", len(cross_store_merged))
        out("UNMATCHED:", len(unmatched))
        out("MERGE RATE:", round(100 * len(cross_store_merged) / max(1, len(target_products)), 2))
    unmatched_statuses = Counter()
    for pid in sorted(unmatched):
        comparable = {
            other
            for other in titles
            if stores_map[other] != stores_map[pid] and categories_map[other] == categories_map[pid]
        }
        comparisons = neighbors[pid]
        compared = {other for other, pair, entry in comparisons}
        candidate_ids = ctx.neighbors.get(pid, set())
        status_counts = Counter(entry["status"] for _, _, entry in comparisons)
        eligible = [item for item in comparisons if item[2]["status"] == "eligible"]
        if not candidate_ids:
            primary_reason = "NO CROSS-STORE CANDIDATE"
        elif not comparisons:
            primary_reason = "CANDIDATE NOT EVALUATED"
        elif eligible:
            primary_reason = "ELIGIBLE PAIR NOT MERGED: RANKING / MUTUAL BEST / GROUP ACCEPTANCE"
        elif len(status_counts) == 1:
            primary_reason = next(iter(status_counts))
        else:
            primary_reason = "MULTIPLE REJECTION REASONS"
        unmatched_statuses[primary_reason] += 1
        # Diagnostic order only.
        # It is not the engine ranking.
        ordered = sorted(
            comparisons,
            key=lambda item: (
                item[2]["status"] == "eligible",
                item[2]["status"] in V13_REVIEW_STATUSES,
                item[2].get("score") or 0,
                len(item[2].get("matched", [])),
            ),
            reverse=True,
        )
        for out in (summary, detail):
            out("\n" + "=" * 80)
            out(f"PRODUCT #{pid}:", titles[pid])
            out("Possible cross-store products:", len(comparable))
            out("Candidate generation:", len(candidate_ids))
            out("Actually compared:", len(compared))
            out("Excluded before comparison:", len(comparable - candidate_ids))
            out("Not evaluated candidates:", sorted(candidate_ids - compared))
            out("Status counts:", dict(status_counts))
            out("PRIMARY REASON:", primary_reason)
        # Compact overview: five most relevant
        # diagnostic candidates.
        for other, pair, entry in ordered[:5]:
            summary("\nCANDIDATE:", f"#{other}", titles[other])
            summary("Status:", entry["status"])
            summary("Score:", entry.get("score"))
            summary("Ratio:", entry.get("ratio"))
            summary("Reason:", explain_status(entry))
            summary("Hard conflicts:", entry.get("hard", []))
            summary("Soft conflicts:", entry.get("soft", []))
            summary("Unresolved variants:", entry.get("variant_unknown", []))
            for section, event in events_by_pair.get(tuple(sorted(pair)), []):
                if any(marker in section for marker in ("CONTRAST", "REVIEW")):
                    summary(section, event)
        # Complete list of all actual comparisons.
        detail("\nALL COMPARED PRODUCTS:", len(ordered))
        for other, pair, entry in ordered:
            detail("\n" + "-" * 60)
            detail(f"OTHER #{other}:", titles[other])
            detail("Store:", stores_map[other])
            detail("ENGINE STATUS:", entry["status"])
            detail("EXPLANATION:", explain_status(entry))
            detail("Score:", entry.get("score"))
            detail("Positive:", entry.get("positive"))
            detail("Penalty:", entry.get("penalty"))
            detail("Ratio:", entry.get("ratio"))
            detail("\nMATCHED SPECIFICATIONS")
            for item in entry.get("matched", []):
                detail(item)
            detail("\nHARD CONFLICTS")
            for item in entry.get("hard", []):
                detail(item)
            detail("\nSOFT CONFLICTS")
            for item in entry.get("soft", []):
                detail(item)
            detail("\nUNRESOLVED VARIANTS")
            for item in entry.get("variant_unknown", []):
                detail(item)
            # Exact engine diagnostic events.
            detail("\nALGORITHM EVENTS")
            for section, event in events_by_pair.get(tuple(sorted(pair)), []):
                detail(section, event)
            # Original and normalized attributes.
            # These are diagnostic comparisons, not
            # automatically actual rejection reasons.
            aa = attributes.get(pid, {})
            bb = attributes.get(other, {})
            detail("\nRAW ATTRIBUTE DIFFERENCES (DIAGNOSTIC ONLY)")
            for f in sorted(set(aa) | set(bb)):
                va = {item["normalized"] for item in aa.get(f, [])}
                vb = {item["normalized"] for item in bb.get(f, [])}
                if va == vb:
                    continue
                detail({"filter": f, "source": aa.get(f, []), "candidate": bb.get(f, [])})
            # Show whether candidate was merged
            # with another product instead.
            other_partners = [b if a == other else a for a, b in approved if other in (a, b)]
            detail("Candidate approved partners:", other_partners)
        detail("\nNOT PASSED BY CANDIDATE GENERATION")
        for other in sorted(comparable - candidate_ids):
            detail(f"#{other}:", titles[other])
    for out in (summary, detail):
        out("\n" + "=" * 80)
        out("UNMATCHED PRODUCT REASON SUMMARY")
        out(dict(unmatched_statuses))
    # Export exact ranking structures separately.
    # Do not invent the ranking rejection reason.
    detail("\nENGINE RANKINGS")
    detail(pformat(result.get("rankings", {})))
    detail("\nENGINE MUTUAL PAIRS")
    detail(pformat(result.get("mutual_pairs", [])))
    detail("\nAPPROVED GROUPS")
    detail(pformat(result.get("approved_groups", [])))
    return (summary_lines, detail_lines)
