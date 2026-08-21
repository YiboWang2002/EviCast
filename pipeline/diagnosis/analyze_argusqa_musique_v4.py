"""Freeze and evaluate topology-aware ARGUS v4 across Qwen and Phi-4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.diagnosis.analyze_argusqa_musique_v3 import (
    bootstrap_gain,
    correlations,
    interval,
    load,
    stratified_groups,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs/eval_results"
KEYS = ROOT / "outputs/diagnostics/argusqa_musique_v4_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/argusqa_musique_v4_decisions.json"
OUTPUT = ROOT / "outputs/analysis/argusqa_musique_v4.json"
PROTOCOL = "ARGUS-MuSiQue v4 Topology-Aware Cross-Generator Protocol"
GENERATORS = ("qwen", "phi4")
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf")
COUNT_STATES = (0, 1, 2)
TOPOLOGY_STATES = ("N", "A", "AB")
REPEATS = 10_000
SEED = 20260817


def cal_path(generator: str, arm: str) -> Path:
    return RESULTS / f"argusqa_musique_v4_{generator}_cal_{arm}.json"


def final_path(generator: str, arm: str) -> Path:
    return RESULTS / f"argusqa_musique_v4_{generator}_final_{arm}.json"


def curve(deltas: dict, groups: dict[int, np.ndarray], states: tuple) -> dict:
    return {
        str(hop): {str(state): float(np.mean(deltas[state][indices])) for state in states}
        for hop, indices in groups.items()
    }


def mixture_point(deltas: dict, item_states: np.ndarray, groups: dict[int, np.ndarray], states: tuple) -> float:
    total = len(item_states)
    value = 0.0
    for _, indices in groups.items():
        conditional = sum(
            float(np.mean(item_states[indices] == state)) * float(np.mean(deltas[state][indices]))
            for state in states
        )
        value += len(indices) / total * conditional
    return value


def mixture_bootstrap(
    deltas: dict,
    item_states: np.ndarray,
    groups: dict[int, np.ndarray],
    states: tuple,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.empty(REPEATS)
    total = len(item_states)
    for repeat in range(REPEATS):
        value = 0.0
        for _, indices in groups.items():
            selected = rng.choice(indices, len(indices), replace=True)
            conditional = sum(
                float(np.mean(item_states[selected] == state)) * float(np.mean(deltas[state][selected]))
                for state in states
            )
            value += len(indices) / total * conditional
        draws[repeat] = value
    return draws


def v2_point_draws(
    misleading: np.ndarray,
    supportive: np.ndarray,
    count_states: np.ndarray,
    groups: dict[int, np.ndarray],
    seed: int,
) -> tuple[float, np.ndarray]:
    reliability = count_states.astype(float) / 2.0
    per_item = reliability * supportive + (1.0 - reliability) * misleading
    rng = np.random.default_rng(seed)
    draws = np.empty(REPEATS)
    for repeat in range(REPEATS):
        selected = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in groups.values()])
        draws[repeat] = float(np.mean(per_item[selected]))
    return float(np.mean(per_item)), draws


def main() -> None:
    keys = json.loads(KEYS.read_text(encoding="utf-8"))
    response_curves, decisions = {}, {}
    for generator_index, generator in enumerate(GENERATORS):
        base_rows = load(cal_path(generator, "base"))
        ids = list(base_rows)
        if ids != keys["calibration_ids"]:
            raise RuntimeError(f"{generator} calibration IDs do not match v4 keys")
        base = np.asarray([base_rows[item_id]["f1"] for item_id in ids], dtype=float)
        groups = stratified_groups(base_rows, ids)
        arm_names = (
            "misleading", "partial", "supportive", "no_answer", "answer_only", "answer_bridge"
        )
        arms = {name: load(cal_path(generator, name)) for name in arm_names}
        if any(set(rows) != set(ids) for rows in arms.values()):
            raise RuntimeError(f"{generator} controlled arms are not aligned")
        arm_delta = {
            name: np.asarray([rows[item_id]["f1"] for item_id in ids], dtype=float) - base
            for name, rows in arms.items()
        }
        count_delta = {0: arm_delta["misleading"], 1: arm_delta["partial"], 2: arm_delta["supportive"]}
        topology_delta = {
            "N": arm_delta["no_answer"],
            "A": arm_delta["answer_only"],
            "AB": arm_delta["answer_bridge"],
        }
        response_curves[generator] = {
            "count_v3_by_hop": curve(count_delta, groups, COUNT_STATES),
            "topology_v4_by_hop": curve(topology_delta, groups, TOPOLOGY_STATES),
        }
        decisions[generator] = {}
        for retriever_index, name in enumerate(RETRIEVERS):
            key = keys["retrievers"][name]
            count_states = np.asarray(key["count_state_by_item"], dtype=int)
            topology_states = np.asarray(key["topology_state_by_item"], dtype=str)
            margin = float(key["representation_margin"])

            v2_point, v2_draws = v2_point_draws(
                count_delta[0], count_delta[2], count_states, groups,
                SEED + 1000 * generator_index + retriever_index,
            )
            v3_point = mixture_point(count_delta, count_states, groups, COUNT_STATES)
            v3_draws = mixture_bootstrap(
                count_delta, count_states, groups, COUNT_STATES,
                SEED + 1000 * generator_index + 100 + retriever_index,
            )
            v4_point = mixture_point(topology_delta, topology_states, groups, TOPOLOGY_STATES)
            v4_draws = mixture_bootstrap(
                topology_delta, topology_states, groups, TOPOLOGY_STATES,
                SEED + 1000 * generator_index + 200 + retriever_index,
            )
            actual_rows = load(cal_path(generator, f"actual_{name}"))
            if set(actual_rows) != set(ids):
                raise RuntimeError(f"{generator}/{name} direct arm is not aligned")
            direct_delta = np.asarray([actual_rows[item_id]["f1"] for item_id in ids], dtype=float) - base
            direct_draws = bootstrap_gain(
                direct_delta, groups, SEED + 1000 * generator_index + 300 + retriever_index
            )
            method_rows = {}
            for method, point, draws in (
                ("v2", v2_point, v2_draws),
                ("v3", v3_point, v3_draws),
                ("v4", v4_point, v4_draws),
                ("direct", float(np.mean(direct_delta)), direct_draws),
            ):
                ci = interval(draws)
                method_rows[method] = {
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
                "methods": method_rows,
            }

    frozen = {
        "protocol": PROTOCOL,
        "development_disclosure": "topology states specified after prior Phi count-state failure",
        "num_calibration": len(keys["calibration_ids"]),
        "response_curves": response_curves,
        "decisions": decisions,
        "v4_final_outputs_or_roles_used": False,
    }
    if not DECISIONS.exists():
        DECISIONS.parent.mkdir(parents=True, exist_ok=True)
        DECISIONS.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif json.loads(DECISIONS.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("Frozen v4 decisions changed")

    final_available = all(
        final_path(generator, "base").exists()
        and all(final_path(generator, f"actual_{name}").exists() for name in RETRIEVERS)
        for generator in GENERATORS
    )
    result = {**frozen, "final_complete": final_available}
    if final_available:
        cells = []
        for generator_index, generator in enumerate(GENERATORS):
            final_base_rows = load(final_path(generator, "base"))
            final_ids = list(final_base_rows)
            final_base = np.asarray([final_base_rows[item_id]["f1"] for item_id in final_ids], dtype=float)
            final_groups = stratified_groups(final_base_rows, final_ids)
            for retriever_index, name in enumerate(RETRIEVERS):
                actual_rows = load(final_path(generator, f"actual_{name}"))
                if set(actual_rows) != set(final_ids):
                    raise RuntimeError(f"{generator}/{name} final arm is not aligned")
                actual = np.asarray([actual_rows[item_id]["f1"] for item_id in final_ids], dtype=float)
                delta = actual - final_base
                ci = interval(
                    bootstrap_gain(delta, final_groups, SEED + 2000 + 1000 * generator_index + retriever_index)
                )
                row = result["decisions"][generator][name]
                row["final"] = {
                    "base_f1": float(np.mean(final_base)),
                    "actual_f1": float(np.mean(actual)),
                    "gain": float(np.mean(delta)),
                    "ci95": ci,
                    "beneficial": bool(ci[0] > 0),
                }
                for method in ("v2", "v3", "v4", "direct"):
                    row["methods"][method]["agrees"] = (
                        row["methods"][method]["enable"] == row["final"]["beneficial"]
                    )
                cells.append((generator, name, row))

        summary = {"cells": len(cells), "by_method": {}, "by_generator": {}}
        for method in ("v2", "v3", "v4", "direct"):
            predicted = np.asarray([row["methods"][method]["prediction"] for _, _, row in cells])
            observed = np.asarray([row["final"]["gain"] for _, _, row in cells])
            pearson, spearman = correlations(predicted, observed)
            summary["by_method"][method] = {
                "agreement": int(sum(row["methods"][method]["agrees"] for _, _, row in cells)),
                "false_enables": int(sum(row["methods"][method]["enable"] and not row["final"]["beneficial"] for _, _, row in cells)),
                "false_rejects": int(sum((not row["methods"][method]["enable"]) and row["final"]["beneficial"] for _, _, row in cells)),
                "mae": float(np.mean(np.abs(predicted - observed))),
                "pearson": pearson,
                "spearman": spearman,
            }
        for generator in GENERATORS:
            generator_cells = [row for cell_generator, _, row in cells if cell_generator == generator]
            observed = np.asarray([row["final"]["gain"] for row in generator_cells])
            summary["by_generator"][generator] = {
                method: {
                    "mae": float(np.mean(np.abs(np.asarray([row["methods"][method]["prediction"] for row in generator_cells]) - observed))),
                    "agreement": int(sum(row["methods"][method]["agrees"] for row in generator_cells)),
                }
                for method in ("v2", "v3", "v4", "direct")
            }
        v4_better_both = 0
        for _, _, row in cells:
            truth = row["final"]["gain"]
            error4 = abs(row["methods"]["v4"]["prediction"] - truth)
            if error4 < abs(row["methods"]["v2"]["prediction"] - truth) and error4 < abs(
                row["methods"]["v3"]["prediction"] - truth
            ):
                v4_better_both += 1
        summary["v4_lower_error_than_both_v2_v3_cells"] = v4_better_both
        summary["decision_calls"] = {
            "v2": 3 * len(keys["calibration_ids"]),
            "v3": 4 * len(keys["calibration_ids"]),
            "v4": 4 * len(keys["calibration_ids"]),
            "direct": 5 * len(keys["calibration_ids"]),
        }
        summary["decision_calls_scope"] = "per_generator"
        summary["decision_calls_total_two_generators"] = {
            method: 2 * calls for method, calls in summary["decision_calls"].items()
        }
        result["summary"] = summary
        criteria = {
            "at_least_seven_decisions_correct_and_zero_false_enables": summary["by_method"]["v4"]["agreement"] >= 7
            and summary["by_method"]["v4"]["false_enables"] == 0,
            "v4_combined_mae_better_than_all_comparators": all(
                summary["by_method"]["v4"]["mae"] < summary["by_method"][method]["mae"]
                for method in ("v2", "v3", "direct")
            ),
            "v4_better_than_both_count_models_in_six_cells": v4_better_both >= 6,
            "v4_each_generator_mae_no_worse_than_direct": all(
                summary["by_generator"][generator]["v4"]["mae"]
                <= summary["by_generator"][generator]["direct"]["mae"]
                for generator in GENERATORS
            ),
        }
        result["pre_registered_conclusion"] = {**criteria, "v4_full_success_criterion_met": all(criteria.values())}

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
