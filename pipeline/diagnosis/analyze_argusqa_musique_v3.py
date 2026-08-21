"""Freeze and prospectively evaluate the ARGUS-MuSiQue v3 estimator."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs/eval_results"
STATE_KEYS = ROOT / "outputs/diagnostics/argusqa_musique_v3_state_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/argusqa_musique_v3_decisions.json"
OLD_ANALYSIS = ROOT / "outputs/analysis/argusqa_musique.json"
OUTPUT = ROOT / "outputs/analysis/argusqa_musique_v3.json"
PROTOCOL = "ARGUS-MuSiQue Nonlinear Evidence Response Protocol v3.0"
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf")
REPEATS = 10_000
SEED = 20260815


def load(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"]: row for row in payload["samples"]}


def interval(draws: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def correlations(first: np.ndarray, second: np.ndarray) -> tuple[float | None, float | None]:
    if len(first) < 3 or np.all(first == first[0]) or np.all(second == second[0]):
        return None, None
    return float(pearsonr(first, second).statistic), float(spearmanr(first, second).statistic)


def stratified_groups(rows: dict[str, dict], ids: list[str]) -> dict[int, np.ndarray]:
    groups: dict[int, list[int]] = defaultdict(list)
    for index, item_id in enumerate(ids):
        groups[int(rows[item_id]["hop_count"])].append(index)
    return {hop: np.asarray(indices, dtype=int) for hop, indices in sorted(groups.items())}


def response_curve(deltas: dict[int, np.ndarray], groups: dict[int, np.ndarray]) -> dict[str, dict[str, float]]:
    return {
        str(hop): {str(state): float(np.mean(deltas[state][indices])) for state in (0, 1, 2)}
        for hop, indices in groups.items()
    }


def utility(
    deltas: dict[int, np.ndarray], states: np.ndarray, groups: dict[int, np.ndarray]
) -> tuple[float, dict[str, dict[str, float]]]:
    weights = {hop: len(indices) / len(states) for hop, indices in groups.items()}
    probabilities = {
        str(hop): {str(state): float(np.mean(states[indices] == state)) for state in (0, 1, 2)}
        for hop, indices in groups.items()
    }
    estimate = 0.0
    for hop, indices in groups.items():
        estimate += weights[hop] * sum(
            float(np.mean(states[indices] == state)) * float(np.mean(deltas[state][indices]))
            for state in (0, 1, 2)
        )
    return estimate, probabilities


def bootstrap_utility(
    deltas: dict[int, np.ndarray], states: np.ndarray, groups: dict[int, np.ndarray], seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.empty(REPEATS)
    total = len(states)
    for repeat in range(REPEATS):
        value = 0.0
        for _, indices in groups.items():
            selected = rng.choice(indices, len(indices), replace=True)
            state_values = states[selected]
            conditional = sum(
                float(np.mean(state_values == state)) * float(np.mean(deltas[state][selected]))
                for state in (0, 1, 2)
            )
            value += len(indices) / total * conditional
        draws[repeat] = value
    return draws


def bootstrap_gain(delta: np.ndarray, groups: dict[int, np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.empty(REPEATS)
    for repeat in range(REPEATS):
        selected = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in groups.values()])
        draws[repeat] = float(np.mean(delta[selected]))
    return draws


def main() -> None:
    state_payload = json.loads(STATE_KEYS.read_text(encoding="utf-8"))
    old = json.loads(OLD_ANALYSIS.read_text(encoding="utf-8"))
    base_rows = load(RESULTS / "argusqa_musique_cal_base.json")
    arm_rows = {
        0: load(RESULTS / "argusqa_musique_cal_misleading.json"),
        1: load(RESULTS / "argusqa_musique_cal_partial.json"),
        2: load(RESULTS / "argusqa_musique_cal_supportive.json"),
    }
    ids = list(base_rows)
    if ids != state_payload["calibration_ids"] or any(set(rows) != set(ids) for rows in arm_rows.values()):
        raise RuntimeError("V3 calibration arms/state keys are not aligned")
    base = np.asarray([base_rows[item_id]["f1"] for item_id in ids], dtype=float)
    deltas = {
        state: np.asarray([rows[item_id]["f1"] for item_id in ids], dtype=float) - base
        for state, rows in arm_rows.items()
    }
    groups = stratified_groups(base_rows, ids)
    curve = response_curve(deltas, groups)

    decisions = {}
    for retriever_index, name in enumerate(RETRIEVERS):
        key = state_payload["retrievers"][name]
        states = np.asarray(key["state_by_item"], dtype=int)
        estimate, probabilities = utility(deltas, states, groups)
        draws = bootstrap_utility(deltas, states, groups, SEED + retriever_index)
        ci = interval(draws)
        margin = float(key["representation_margin"])
        decisions[name] = {
            "representation_margin": margin,
            "representation_pass": margin > 0.05,
            "state_probability_by_hop": probabilities,
            "predicted_utility_v3": estimate,
            "predicted_utility_v3_ci95": ci,
            "utility_lcb95": ci[0],
            "enable_rag": bool(margin > 0.05 and ci[0] > 0),
            "frozen_v2_prediction": float(old["decisions"][name]["predicted_utility"]),
            "frozen_v2_enable": bool(old["decisions"][name]["enable_rag"]),
            "frozen_direct_calibration_gain": float(old["decisions"][name]["direct_calibration"]["actual_gain"]),
            "frozen_direct_enable": bool(old["decisions"][name]["direct_calibration"]["enable_rag"]),
        }

    frozen = {
        "protocol": PROTOCOL,
        "development_disclosure": "specified after v2 old-final failure; prospective final untouched",
        "num_calibration": len(ids),
        "shared_generator_calibration_calls": 4 * len(ids),
        "response_curve_by_hop": curve,
        "decisions": decisions,
        "prospective_final_answers_or_supporting_annotations_used": False,
    }
    if not DECISIONS.exists():
        DECISIONS.parent.mkdir(parents=True, exist_ok=True)
        DECISIONS.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif json.loads(DECISIONS.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("Frozen v3 decisions changed")

    final_base_path = RESULTS / "argusqa_musique_v3_final_base.json"
    final_available = final_base_path.exists() and all(
        (RESULTS / f"argusqa_musique_v3_final_actual_{name}.json").exists() for name in RETRIEVERS
    )
    result = {**frozen, "prospective_final_complete": final_available}
    if final_available:
        final_base_rows = load(final_base_path)
        final_ids = list(final_base_rows)
        final_base = np.asarray([final_base_rows[item_id]["f1"] for item_id in final_ids], dtype=float)
        final_groups = stratified_groups(final_base_rows, final_ids)
        for retriever_index, name in enumerate(RETRIEVERS):
            actual_rows = load(RESULTS / f"argusqa_musique_v3_final_actual_{name}.json")
            if set(actual_rows) != set(final_ids):
                raise RuntimeError(f"Prospective final rows are not aligned for {name}")
            actual = np.asarray([actual_rows[item_id]["f1"] for item_id in final_ids], dtype=float)
            delta = actual - final_base
            ci = interval(bootstrap_gain(delta, final_groups, SEED + 100 + retriever_index))
            row = result["decisions"][name]
            row["prospective_final"] = {
                "base_f1": float(np.mean(final_base)),
                "actual_f1": float(np.mean(actual)),
                "gain": float(np.mean(delta)),
                "ci95": ci,
                "beneficial": bool(ci[0] > 0),
            }
            row["v3_agrees"] = row["enable_rag"] == row["prospective_final"]["beneficial"]

        rows = [result["decisions"][name] for name in RETRIEVERS]
        observed = np.asarray([row["prospective_final"]["gain"] for row in rows])
        v3 = np.asarray([row["predicted_utility_v3"] for row in rows])
        v2 = np.asarray([row["frozen_v2_prediction"] for row in rows])
        direct = np.asarray([row["frozen_direct_calibration_gain"] for row in rows])
        summary = {
            "retrievers": len(rows),
            "v3_agreement": int(sum(row["v3_agrees"] for row in rows)),
            "v3_false_enables": int(sum(row["enable_rag"] and not row["prospective_final"]["beneficial"] for row in rows)),
            "v3_false_rejects": int(sum((not row["enable_rag"]) and row["prospective_final"]["beneficial"] for row in rows)),
            "v3_mae": float(np.mean(np.abs(v3 - observed))),
            "v2_mae": float(np.mean(np.abs(v2 - observed))),
            "direct_mae": float(np.mean(np.abs(direct - observed))),
            "v3_lower_error_than_v2_cells": int(np.sum(np.abs(v3 - observed) < np.abs(v2 - observed))),
            "v3_lower_error_than_direct_cells": int(np.sum(np.abs(v3 - observed) < np.abs(direct - observed))),
            "decision_generator_calls_v3": 4 * len(ids),
            "decision_generator_calls_direct": (len(RETRIEVERS) + 1) * len(ids),
            "generator_call_reduction": 1.0 - (4 * len(ids)) / ((len(RETRIEVERS) + 1) * len(ids)),
        }
        for label, values in (("v3", v3), ("v2", v2), ("direct", direct)):
            pearson, spearman = correlations(values, observed)
            summary[f"{label}_pearson"] = pearson
            summary[f"{label}_spearman"] = spearman
        result["summary"] = summary
        criteria = {
            "all_decisions_correct_and_no_false_enables": summary["v3_agreement"] == 4 and summary["v3_false_enables"] == 0,
            "v3_mae_strictly_better_than_v2": summary["v3_mae"] < summary["v2_mae"],
            "v3_mae_no_worse_than_direct": summary["v3_mae"] <= summary["direct_mae"],
            "v3_better_than_v2_in_at_least_three_cells": summary["v3_lower_error_than_v2_cells"] >= 3,
        }
        result["pre_registered_conclusion"] = {
            **criteria,
            "v3_full_success_criterion_met": all(criteria.values()),
        }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
