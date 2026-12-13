"""Unit anomalies."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from dedup_engine.config.global_config import (
    BRAND_SPEC_KEYS,
    MODEL_SPEC_KEYS,
)
from dedup_engine.config.matching import (
    V13_MIN_AGREEMENT,
    V13_MIN_FAMILIES,
    V13_MIN_PAIRS,
    V13_MIN_VALUES,
    V13_NAME_THRESHOLD,
    V13_REFERENCE_MIN_RATIO,
)
from dedup_engine.core.job_context import JobContext
from dedup_engine.diagnostics.variant_review import trace
from dedup_engine.learning.observed_units import parse_quantity, unit_relation
from dedup_engine.learning.value_similarity import ensure_context_embeddings


def quantity_context(ctx: JobContext, record, unit):
    return (str(ctx.stores[record["pid"]]), record["cat"], record["name"], unit)


def build_profiles(ctx: JobContext):
    by_product = defaultdict(lambda: defaultdict(list))
    profiles = defaultdict(lambda: defaultdict(set))
    population = defaultdict(set)
    for record in ctx.records:
        if record["boolean"] or record.get("name") in BRAND_SPEC_KEYS | MODEL_SPEC_KEYS:
            continue
        raw = parse_quantity(ctx, record.get("raw_value"))
        if not raw:
            continue
        context = quantity_context(ctx, record, raw["unit"])
        item = {
            "pid": record["pid"],
            "filter": record["filter"],
            "context": context,
            "number": raw["number"],
            "unit": raw["unit"],
            "parsed_unit": raw["parsed_unit"],
            "value": record["value"],
        }
        by_product[record["pid"]][record["name"]].append(item)
        profiles[context][raw["number"]].add(record["value"])
        population[context].add(record["pid"])
    return (by_product, profiles, population)


def learn_unit_anomalies(ctx: JobContext):
    by_product, profiles, population = build_profiles(ctx)
    ctx.unit_profiles.clear()
    ctx.unit_profiles.update(profiles)
    signatures = ctx.evidence.get("model_signatures", {})
    names = {record["name"] for record in ctx.records}
    ensure_context_embeddings(ctx, names)
    observations = defaultdict(list)
    for a, b in sorted(ctx.seed_pairs):
        sa = signatures.get(a)
        sb = signatures.get(b)
        if not sa or not sb:
            continue
        if not (sa["known"] and sb["known"] and sa["anchor"] == sb["anchor"]):
            continue
        family = (ctx.categories[a], sa["anchor"])
        for x, y in ((a, b), (b, a)):
            if str(ctx.stores[x]) == str(ctx.stores[y]):
                continue
            for source_values in by_product[x].values():
                if len(source_values) != 1:
                    continue
                source = source_values[0]
                for target_values in by_product[y].values():
                    if len(target_values) != 1:
                        continue
                    target = target_values[0]
                    sc = source["context"]
                    tc = target["context"]
                    if sc[1] != tc[1]:
                        continue
                    if source["filter"] == target["filter"]:
                        similarity = 1.0
                    else:
                        similarity = float(
                            np.dot(ctx.context_embeddings[sc[2]], ctx.context_embeddings[tc[2]])
                        )
                    if similarity < V13_NAME_THRESHOLD:
                        continue
                    key = (sc, tc[:3])
                    observations[key].append(
                        {
                            "family": family,
                            "pair": (x, y),
                            "source": source,
                            "target": target,
                            "name_similarity": similarity,
                        }
                    )
    candidates = []
    for (source_context, target_base), rows in observations.items():
        if len(rows) < V13_MIN_PAIRS:
            continue
        target_units = {row["target"]["unit"] for row in rows}
        for target_unit in target_units:
            target_context = (*target_base, target_unit)
            relation = unit_relation(ctx, source_context[3], target_unit)
            if relation is None:
                continue
            # Prefer the reference context with
            # substantially greater observed support.
            source_population = len(population[source_context])
            target_population = len(population[target_context])
            if target_population < (source_population * V13_REFERENCE_MIN_RATIO):
                continue

            def is_match(row):
                return (
                    row["target"]["unit"] == target_unit
                    and row["source"]["number"] == row["target"]["number"]
                    and row["target"]["value"] != row["source"]["value"]
                    and row["target"]["parsed_unit"] is not None
                )

            matched = [row for row in rows if is_match(row)]
            families = {row["family"] for row in matched}
            values = {row["source"]["number"] for row in matched}
            agreement = len(matched) / len(rows)
            # Leave-one-family-out validation.
            validation_total = 0
            validation_correct = 0
            for family in {row["family"] for row in rows}:
                train = [row for row in rows if row["family"] != family]
                test = [row for row in rows if row["family"] == family]
                train_matches = [row for row in train if is_match(row)]
                if len(train_matches) < 5:
                    continue
                if len({row["family"] for row in train_matches}) < 2:
                    continue
                if len(train_matches) / len(train) < V13_MIN_AGREEMENT:
                    continue
                validation_total += len(test)
                validation_correct += sum(is_match(row) for row in test)
            validation_agreement = validation_correct / validation_total if validation_total else 0.0
            accepted = (
                len(matched) >= V13_MIN_PAIRS
                and len(families) >= V13_MIN_FAMILIES
                and len(values) >= V13_MIN_VALUES
                and agreement >= V13_MIN_AGREEMENT
                and validation_total >= V13_MIN_PAIRS
                and validation_agreement >= V13_MIN_AGREEMENT
            )
            event = {
                "source": source_context,
                "target": target_context,
                "relation": relation,
                "compared_pairs": len(rows),
                "matching_pairs": len(matched),
                "agreement": agreement,
                "families": sorted(families),
                "numeric_values": sorted(values),
                "source_population": source_population,
                "target_population": target_population,
                "validation_total": validation_total,
                "validation_agreement": validation_agreement,
                "accepted": accepted,
                "examples": [
                    (row["pair"], row["source"]["value"], row["target"]["value"]) for row in matched[:10]
                ],
            }
            ctx.unit_audit.append(event)
            if accepted:
                candidates.append(event)
    grouped = defaultdict(list)
    for candidate in candidates:
        grouped[candidate["source"]].append(candidate)
    ctx.unit_rules.clear()
    for context, options in grouped.items():
        # Do not resolve competing unit mappings
        # by choosing an arbitrary winner.
        if len(options) != 1:
            trace("AMBIGUOUS UNIT RULE:", context, options)
            continue
        ctx.unit_rules[context] = options[0]
    trace("LEARNED UNIT RULES:", len(ctx.unit_rules))
    for rule in ctx.unit_rules.values():
        trace(rule)
