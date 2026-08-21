"""Analyze the frozen HotpotQA deployable retriever-configuration extension."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs/eval_results"
KEYS = ROOT / "outputs/diagnostics/argusqa_retriever_extension_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/argusqa_retriever_extension_decisions.json"
OUTPUT = ROOT / "outputs/analysis/argusqa_retriever_extension.json"
V1_OUTPUT = ROOT / "outputs/analysis/argusqa_retriever_reuse.json"
PROTOCOL = "ARGUS Cross-Retriever Reuse — Deployable Configuration Extension v1.0"
RETRIEVERS = (
    "bge_title",
    "bge_lead",
    "bge_128",
    "bm25_title",
    "bm25_lead",
    "tfidf_title",
    "tfidf_lead",
    "rrf_bge_tfidf",
)
REPEATS = 10_000
SEED = 20260814


def load(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"]: row for row in payload["samples"]}


def stratified_indices(strata: dict[str, list[int]], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(group, len(group), replace=True) for group in strata.values()])


def interval(draws: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def actual_path(name: str, split: str) -> Path:
    return RESULTS / f"argusqa_retriever_ext_{split}_{name}.json"


def score_summary(rows: list[dict], generator_calls: int, direct_calls: int) -> dict:
    predicted = np.asarray([row["predicted_utility"] for row in rows])
    direct_predicted = np.asarray([row["direct_calibration"]["actual_gain"] for row in rows])
    observed = np.asarray([row["final"]["gain"] for row in rows])
    oracle_scores = np.asarray([max(row["final"]["base_f1"], row["final"]["actual_f1"]) for row in rows])
    argus_scores = np.asarray([
        row["final"]["actual_f1"] if row["enable_rag"] else row["final"]["base_f1"] for row in rows
    ])
    direct_scores = np.asarray([
        row["final"]["actual_f1"] if row["direct_calibration"]["enable_rag"] else row["final"]["base_f1"]
        for row in rows
    ])
    return {
        "retrievers": len(rows),
        "argus_agreement": int(sum(row["argus_agrees"] for row in rows)),
        "direct_agreement": int(sum(row["direct_agrees"] for row in rows)),
        "argus_false_enables": int(sum(row["enable_rag"] and not row["final"]["beneficial"] for row in rows)),
        "argus_false_rejects": int(sum((not row["enable_rag"]) and row["final"]["beneficial"] for row in rows)),
        "direct_false_enables": int(sum(row["direct_calibration"]["enable_rag"] and not row["final"]["beneficial"] for row in rows)),
        "direct_false_rejects": int(sum((not row["direct_calibration"]["enable_rag"]) and row["final"]["beneficial"] for row in rows)),
        "pearson_predicted_vs_final": float(pearsonr(predicted, observed).statistic),
        "spearman_predicted_vs_final": float(spearmanr(predicted, observed).statistic),
        "mean_absolute_prediction_error": float(np.mean(np.abs(predicted - observed))),
        "direct_pearson_calibration_gain_vs_final": float(pearsonr(direct_predicted, observed).statistic),
        "direct_spearman_calibration_gain_vs_final": float(spearmanr(direct_predicted, observed).statistic),
        "direct_mean_absolute_prediction_error": float(np.mean(np.abs(direct_predicted - observed))),
        "argus_lower_absolute_error_cells": int(
            np.sum(np.abs(predicted - observed) < np.abs(direct_predicted - observed))
        ),
        "argus_macro_regret": float(np.mean(oracle_scores - argus_scores)),
        "direct_macro_regret": float(np.mean(oracle_scores - direct_scores)),
        "argus_decision_generator_calls": generator_calls,
        "direct_decision_generator_calls": direct_calls,
        "generator_call_reduction": 1.0 - generator_calls / direct_calls,
    }


def main() -> None:
    key_payload = json.loads(KEYS.read_text(encoding="utf-8"))
    base_rows = load(RESULTS / "argusqa_hotpotqa_cal_base.json")
    supportive_rows = load(RESULTS / "argusqa_hotpotqa_cal_supportive.json")
    misleading_rows = load(RESULTS / "argusqa_hotpotqa_cal_misleading.json")
    ids = list(base_rows)
    if set(ids) != set(supportive_rows) or set(ids) != set(misleading_rows):
        raise RuntimeError("Shared intervention arms are not aligned")
    base = np.asarray([base_rows[key]["f1"] for key in ids])
    supportive_delta = np.asarray([supportive_rows[key]["f1"] for key in ids]) - base
    misleading_delta = np.asarray([misleading_rows[key]["f1"] for key in ids]) - base
    strata: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(ids):
        row = base_rows[key]
        strata[f"{row['type']}::{row['level']}"] .append(index)

    decisions = {}
    for retriever_index, name in enumerate(RETRIEVERS):
        key = key_payload["retrievers"][name]
        reliability = np.asarray(key["reliability_by_item"], dtype=float)
        rng = np.random.default_rng(SEED + retriever_index)
        draws = np.empty(REPEATS)
        for repeat in range(REPEATS):
            indices = stratified_indices(strata, rng)
            p = float(np.mean(reliability[indices]))
            positive = float(np.mean(supportive_delta[indices]))
            negative = float(np.mean(misleading_delta[indices]))
            draws[repeat] = p * positive + (1 - p) * negative
        p = float(np.mean(reliability))
        utility = p * float(np.mean(supportive_delta)) + (1 - p) * float(np.mean(misleading_delta))
        ci = interval(draws)
        margin = float(key["representation_margin"])
        decisions[name] = {
            "representation_margin": margin,
            "representation_pass": margin > 0.05,
            "retrieval_reliability": p,
            "predicted_utility": utility,
            "predicted_utility_ci95": ci,
            "utility_lcb95": ci[0],
            "enable_rag": margin > 0.05 and ci[0] > 0,
        }

    frozen = {
        "protocol": PROTOCOL,
        "shared_generator_calibration_calls": 3 * len(ids),
        "num_calibration": len(ids),
        "decisions": decisions,
        "final_answers_or_supporting_annotations_used": False,
    }
    if not DECISIONS.exists():
        DECISIONS.parent.mkdir(parents=True, exist_ok=True)
        DECISIONS.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        previous = json.loads(DECISIONS.read_text(encoding="utf-8"))
        if previous != frozen:
            raise RuntimeError("Frozen extension decisions changed")

    direct_available = all(actual_path(name, "calibration").exists() for name in RETRIEVERS)
    final_available = all(actual_path(name, "final").exists() for name in RETRIEVERS)
    result = {**frozen, "direct_calibration_complete": direct_available, "final_complete": final_available}
    if direct_available:
        for retriever_index, name in enumerate(RETRIEVERS):
            actual_rows = load(actual_path(name, "calibration"))
            actual = np.asarray([actual_rows[key]["f1"] for key in ids])
            rng = np.random.default_rng(SEED + 100 + retriever_index)
            draws = np.empty(REPEATS)
            for repeat in range(REPEATS):
                indices = stratified_indices(strata, rng)
                draws[repeat] = float(np.mean((actual - base)[indices]))
            ci = interval(draws)
            result["decisions"][name]["direct_calibration"] = {
                "actual_gain": float(np.mean(actual - base)),
                "ci95": ci,
                "enable_rag": ci[0] > 0,
            }

    if final_available:
        final_base_rows = load(RESULTS / "argusqa_hotpotqa_final_base.json")
        final_ids = list(final_base_rows)
        final_base = np.asarray([final_base_rows[key]["f1"] for key in final_ids])
        final_strata: dict[str, list[int]] = defaultdict(list)
        for index, key in enumerate(final_ids):
            row = final_base_rows[key]
            final_strata[f"{row['type']}::{row['level']}"] .append(index)
        for retriever_index, name in enumerate(RETRIEVERS):
            actual_rows = load(actual_path(name, "final"))
            actual = np.asarray([actual_rows[key]["f1"] for key in final_ids])
            rng = np.random.default_rng(SEED + 200 + retriever_index)
            draws = np.empty(REPEATS)
            for repeat in range(REPEATS):
                indices = stratified_indices(final_strata, rng)
                draws[repeat] = float(np.mean((actual - final_base)[indices]))
            ci = interval(draws)
            beneficial = ci[0] > 0
            row = result["decisions"][name]
            row["final"] = {
                "base_f1": float(np.mean(final_base)),
                "actual_f1": float(np.mean(actual)),
                "gain": float(np.mean(actual - final_base)),
                "ci95": ci,
                "beneficial": beneficial,
            }
            row["argus_agrees"] = bool(row["enable_rag"] == beneficial)
            row["direct_agrees"] = bool(row["direct_calibration"]["enable_rag"] == beneficial)

        extension_rows = list(result["decisions"].values())
        result["summary"] = score_summary(extension_rows, 3 * len(ids), (len(RETRIEVERS) + 1) * len(ids))
        if V1_OUTPUT.exists():
            v1 = json.loads(V1_OUTPUT.read_text(encoding="utf-8"))
            if v1.get("final_complete"):
                combined_rows = list(v1["decisions"].values()) + extension_rows
                result["combined_v1_extension_summary"] = score_summary(
                    combined_rows, 3 * len(ids), (len(combined_rows) + 1) * len(ids)
                )
                deployable_rows = [
                    row for name, row in v1["decisions"].items() if name not in {"oracle", "anti_bge"}
                ] + extension_rows
                result["combined_deployable_only_summary"] = score_summary(
                    deployable_rows, 3 * len(ids), (len(deployable_rows) + 1) * len(ids)
                )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
