"""Freeze and evaluate the prospective EviCast 2WikiMultiHopQA experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.diagnosis.analyze_argusqa_musique_v3 import bootstrap_gain, correlations, interval, load
from pipeline.diagnosis.analyze_argusqa_musique_v4 import curve, mixture_bootstrap, mixture_point, v2_point_draws


RESULTS = ROOT / "outputs/eval_results"
KEYS = ROOT / "outputs/diagnostics/evicast_2wiki_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/evicast_2wiki_decisions.json"
OUTPUT = ROOT / "outputs/analysis/evicast_2wiki.json"
PROTOCOL = "EviCast 2WikiMultiHopQA Prospective Protocol"
GENERATORS = ("qwen", "phi4")
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf")
COUNT_STATES = (0, 1, 2)
TOPOLOGY_STATES = ("N", "A", "AB")
SEED = 20260824


def cal_path(generator: str, arm: str) -> Path:
    return RESULTS / f"evicast_2wiki_{generator}_cal_{arm}.json"


def final_path(generator: str, arm: str) -> Path:
    return RESULTS / f"evicast_2wiki_{generator}_final_{arm}.json"


def groups_from_labels(labels: list[str]) -> dict[str, np.ndarray]:
    values = np.asarray(labels, dtype=str)
    return {label: np.flatnonzero(values == label) for label in sorted(set(labels))}


def main() -> None:
    keys = json.loads(KEYS.read_text(encoding="utf-8"))
    response_curves, decisions = {}, {}
    for generator_index, generator in enumerate(GENERATORS):
        base_rows = load(cal_path(generator, "base"))
        ids = list(base_rows)
        if ids != keys["calibration_ids"]:
            raise RuntimeError(f"{generator} calibration IDs do not match frozen 2Wiki keys")
        base = np.asarray([base_rows[item_id]["f1"] for item_id in ids], dtype=float)
        groups = groups_from_labels(keys["stratum_by_item"])
        arm_names = ("misleading", "partial", "supportive", "no_answer", "answer_only", "answer_bridge")
        arms = {name: load(cal_path(generator, name)) for name in arm_names}
        if any(set(rows) != set(ids) for rows in arms.values()):
            raise RuntimeError(f"{generator} controlled arms are not aligned")
        arm_delta = {
            name: np.asarray([rows[item_id]["f1"] for item_id in ids], dtype=float) - base
            for name, rows in arms.items()
        }
        count_delta = {0: arm_delta["misleading"], 1: arm_delta["partial"], 2: arm_delta["supportive"]}
        topology_delta = {"N": arm_delta["no_answer"], "A": arm_delta["answer_only"], "AB": arm_delta["answer_bridge"]}
        response_curves[generator] = {
            "count_by_stratum": curve(count_delta, groups, COUNT_STATES),
            "topology_by_stratum": curve(topology_delta, groups, TOPOLOGY_STATES),
        }
        decisions[generator] = {}
        for retriever_index, name in enumerate(RETRIEVERS):
            key = keys["retrievers"][name]
            count_states = np.asarray(key["count_state_by_item"], dtype=int)
            topology_states = np.asarray(key["topology_state_by_item"], dtype=str)
            margin = float(key["representation_margin"])
            linear_point, linear_draws = v2_point_draws(
                count_delta[0], count_delta[2], count_states, groups,
                SEED + 1000 * generator_index + retriever_index,
            )
            count_point = mixture_point(count_delta, count_states, groups, COUNT_STATES)
            count_draws = mixture_bootstrap(
                count_delta, count_states, groups, COUNT_STATES,
                SEED + 1000 * generator_index + 100 + retriever_index,
            )
            evicast_point = mixture_point(topology_delta, topology_states, groups, TOPOLOGY_STATES)
            evicast_draws = mixture_bootstrap(
                topology_delta, topology_states, groups, TOPOLOGY_STATES,
                SEED + 1000 * generator_index + 200 + retriever_index,
            )
            actual_rows = load(cal_path(generator, f"actual_{name}"))
            if set(actual_rows) != set(ids):
                raise RuntimeError(f"{generator}/{name} direct arm is not aligned")
            direct_delta = np.asarray([actual_rows[item_id]["f1"] for item_id in ids], dtype=float) - base
            direct_draws = bootstrap_gain(
                direct_delta, groups, SEED + 1000 * generator_index + 300 + retriever_index,
            )
            methods = {}
            for method, point, draws in (
                ("linear", linear_point, linear_draws),
                ("count", count_point, count_draws),
                ("evicast", evicast_point, evicast_draws),
                ("direct", float(np.mean(direct_delta)), direct_draws),
            ):
                ci = interval(draws)
                methods[method] = {
                    "prediction": point,
                    "ci95": ci,
                    "enable": bool((margin > 0.05 if method != "direct" else True) and ci[0] > 0),
                }
            decisions[generator][name] = {
                "representation_margin": margin,
                "count_state_distribution": {
                    str(state): float(np.mean(count_states == state)) for state in COUNT_STATES
                },
                "topology_state_distribution": {
                    state: float(np.mean(topology_states == state)) for state in TOPOLOGY_STATES
                },
                "methods": methods,
            }
    frozen = {
        "protocol": PROTOCOL,
        "development_disclosure": (
            "specified after StrategyQA proof-topology results; only source schema, "
            "aggregate type counts, and aggregate role eligibility were audited"
        ),
        "num_calibration": len(keys["calibration_ids"]),
        "response_curves": response_curves,
        "decisions": decisions,
        "final_outputs_rankings_or_outcomes_used": False,
    }
    if not DECISIONS.exists():
        DECISIONS.parent.mkdir(parents=True, exist_ok=True)
        DECISIONS.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    elif json.loads(DECISIONS.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("Frozen 2Wiki decisions changed")

    final_available = all(
        final_path(generator, "base").exists()
        and all(final_path(generator, f"actual_{name}").exists() for name in RETRIEVERS)
        for generator in GENERATORS
    )
    result = {**frozen, "final_complete": final_available}
    if final_available:
        cells = []
        for generator_index, generator in enumerate(GENERATORS):
            base_rows = load(final_path(generator, "base"))
            final_ids = list(base_rows)
            base = np.asarray([base_rows[item_id]["f1"] for item_id in final_ids], dtype=float)
            groups = groups_from_labels([base_rows[item_id]["type"] for item_id in final_ids])
            for retriever_index, name in enumerate(RETRIEVERS):
                actual_rows = load(final_path(generator, f"actual_{name}"))
                if set(actual_rows) != set(final_ids):
                    raise RuntimeError(f"{generator}/{name} final arm is not aligned")
                actual = np.asarray([actual_rows[item_id]["f1"] for item_id in final_ids], dtype=float)
                delta = actual - base
                ci = interval(
                    bootstrap_gain(delta, groups, SEED + 2000 + 1000 * generator_index + retriever_index)
                )
                row = result["decisions"][generator][name]
                row["final"] = {
                    "base_f1": float(np.mean(base)),
                    "actual_f1": float(np.mean(actual)),
                    "gain": float(np.mean(delta)),
                    "ci95": ci,
                    "beneficial": bool(ci[0] > 0),
                }
                for method in ("linear", "count", "evicast", "direct"):
                    row["methods"][method]["agrees"] = row["methods"][method]["enable"] == row["final"]["beneficial"]
                cells.append((generator, name, row))

        observed = np.asarray([row["final"]["gain"] for _, _, row in cells])
        summary = {"cells": len(cells), "by_method": {}, "by_generator": {}}
        for method in ("linear", "count", "evicast", "direct"):
            predicted = np.asarray([row["methods"][method]["prediction"] for _, _, row in cells])
            pearson, spearman = correlations(predicted, observed)
            summary["by_method"][method] = {
                "agreement": int(sum(row["methods"][method]["agrees"] for _, _, row in cells)),
                "false_enables": int(sum(row["methods"][method]["enable"] and not row["final"]["beneficial"] for _, _, row in cells)),
                "false_rejects": int(sum(not row["methods"][method]["enable"] and row["final"]["beneficial"] for _, _, row in cells)),
                "mae": float(np.mean(np.abs(predicted - observed))),
                "pearson": pearson,
                "spearman": spearman,
            }
        for generator in GENERATORS:
            selected = [row for cell_generator, _, row in cells if cell_generator == generator]
            truth = np.asarray([row["final"]["gain"] for row in selected])
            summary["by_generator"][generator] = {
                method: {
                    "agreement": int(sum(row["methods"][method]["agrees"] for row in selected)),
                    "mae": float(np.mean(np.abs(
                        np.asarray([row["methods"][method]["prediction"] for row in selected]) - truth
                    ))),
                }
                for method in ("linear", "count", "evicast", "direct")
            }
        summary["final_beneficial_cells"] = int(sum(row["final"]["beneficial"] for _, _, row in cells))
        summary["final_non_beneficial_cells"] = len(cells) - summary["final_beneficial_cells"]
        summary["final_negative_point_cells"] = int(sum(row["final"]["gain"] < 0 for _, _, row in cells))
        summary["diagnostic_calls_per_generator"] = {
            "linear": 384, "count": 512, "evicast": 512, "direct": 640,
        }
        summary["evicast_call_reduction_vs_direct"] = 0.20
        result["summary"] = summary
        criteria = {
            "at_least_seven_of_eight_and_zero_false_enables": (
                summary["by_method"]["evicast"]["agreement"] >= 7
                and summary["by_method"]["evicast"]["false_enables"] == 0
            ),
            "evicast_mae_better_than_linear_and_count": all(
                summary["by_method"]["evicast"]["mae"] < summary["by_method"][method]["mae"]
                for method in ("linear", "count")
            ),
            "evicast_mae_better_than_count_within_each_generator": all(
                summary["by_generator"][generator]["evicast"]["mae"]
                < summary["by_generator"][generator]["count"]["mae"]
                for generator in GENERATORS
            ),
            "evicast_mae_no_worse_than_direct_with_fewer_calls": (
                summary["by_method"]["evicast"]["mae"] <= summary["by_method"]["direct"]["mae"]
                and summary["diagnostic_calls_per_generator"]["evicast"]
                < summary["diagnostic_calls_per_generator"]["direct"]
            ),
        }
        result["pre_registered_conclusion"] = {**criteria, "full_success": all(criteria.values())}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
