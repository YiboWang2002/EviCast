"""Frozen EviCast v1.0 retrieval-amenability diagnostic.

The primary decision is intentionally small and immutable:

    margin = held-out LogisticRegression accuracy - held-out majority accuracy
    enable_rag = margin > 0.05

Permutation selectivity and nonlinear probes are validity audits. They are
reported but never used to retune the frozen threshold or silently replace the
primary decision.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


EVICAST_PROTOCOL_VERSION = "1.0"
EVICAST_MARGIN_THRESHOLD = 0.05
EVICAST_SEED = 0
EVICAST_CONTROL_REPEATS = 10


def _validate_arrays(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = np.asarray(x_train, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    if x_train.ndim != 2 or x_test.ndim != 2:
        raise ValueError("EviCast expects 2-D train/test feature matrices")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Train/test feature dimensions differ")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Feature/label lengths differ")
    if not len(x_train) or not len(x_test):
        raise ValueError("EviCast requires non-empty train and held-out test sets")
    if len(np.unique(y_train)) < 2:
        raise ValueError("EviCast requires at least two training classes")
    return x_train, y_train, x_test, y_test


def _encode_labels(y_train: np.ndarray, y_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder().fit(np.concatenate([y_train, y_test]))
    return encoder.transform(y_train), encoder.transform(y_test)


def _linear_score(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # This exact probe family matches the frozen prospective experiments. C is
    # selected from the same fixed, small grid; it is not tuned per RAG result.
    scores = []
    for c_value in (0.01, 0.1, 1.0):
        probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                max_iter=5000,
                class_weight="balanced",
                solver="liblinear",
                dual=True,
                random_state=EVICAST_SEED,
            ),
        )
        probe.fit(x_train, y_train)
        scores.append(float(probe.score(x_test, y_test)))
    return max(scores)


def _fit_linear_for_c(
    x_train: np.ndarray,
    y_train: np.ndarray,
    c_value: float,
):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            max_iter=5000,
            class_weight="balanced",
            solver="liblinear",
            dual=True,
            random_state=EVICAST_SEED,
        ),
    )
    probe.fit(x_train, y_train)
    return probe


def _safe_splits(
    y: np.ndarray,
    n_splits: int,
    seed: int,
    groups: np.ndarray | None = None,
):
    """Return deterministic folds, falling back to KFold for singleton classes."""
    from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold

    if groups is not None:
        groups = np.asarray(groups)
        unique_groups = np.unique(groups)
        folds = min(n_splits, len(unique_groups))
        if folds < 2:
            raise ValueError("Group-disjoint EviCast diagnosis requires at least two groups")
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y, groups))

    min_count = min(Counter(y.tolist()).values())
    if min_count >= 2:
        folds = min(n_splits, min_count)
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), y))
    folds = min(n_splits, len(y))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y))))


def _nested_linear_oof_predictions(
    x: np.ndarray,
    y: np.ndarray,
    *,
    outer_splits: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float]]:
    predictions = np.full(len(y), -1, dtype=np.int64)
    chosen_c: list[float] = []
    outer = _safe_splits(y, outer_splits, seed, groups)
    for fold_id, (train_idx, valid_idx) in enumerate(outer):
        train_groups = groups[train_idx] if groups is not None else None
        inner = _safe_splits(
            y[train_idx], min(3, outer_splits), seed + fold_id + 1, train_groups
        )
        mean_scores: dict[float, float] = {}
        for c_value in (0.01, 0.1, 1.0):
            scores = []
            for inner_train, inner_valid in inner:
                model = _fit_linear_for_c(
                    x[train_idx][inner_train],
                    y[train_idx][inner_train],
                    c_value,
                )
                scores.append(
                    float(model.score(x[train_idx][inner_valid], y[train_idx][inner_valid]))
                )
            mean_scores[c_value] = float(np.mean(scores))
        # Stable tie-break: prefer the stronger regularizer (smaller C).
        best_c = max(mean_scores, key=lambda value: (mean_scores[value], -value))
        chosen_c.append(best_c)
        model = _fit_linear_for_c(x[train_idx], y[train_idx], best_c)
        predictions[valid_idx] = model.predict(x[valid_idx])
    if np.any(predictions < 0):
        raise RuntimeError("Nested OOF did not produce one prediction per calibration item")
    return predictions, chosen_c


def _knn_score(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    scores = []
    for neighbors in (5, 15, 31):
        if neighbors >= len(y_train):
            continue
        probe = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=neighbors),
        )
        probe.fit(x_train, y_train)
        scores.append(float(probe.score(x_test, y_test)))
    return max(scores) if scores else float("nan")


def _mlp_score(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128,),
            max_iter=1000,
            early_stopping=True,
            random_state=EVICAST_SEED,
        ),
    )
    probe.fit(x_train, y_train)
    return float(probe.score(x_test, y_test))


def _permutation_control(
    probe_fn,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    repeats: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(EVICAST_SEED)
    scores = [
        probe_fn(x_train, rng.permutation(y_train), x_test, y_test)
        for _ in range(repeats)
    ]
    return float(np.mean(scores)), float(np.std(scores))


def diagnose_retrieval_amenability(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    name: str = "unnamed-task-key",
    run_nonlinear_audits: bool = True,
    control_repeats: int = EVICAST_CONTROL_REPEATS,
) -> dict[str, Any]:
    """Run the frozen EviCast diagnostic and return a serializable record."""

    x_train, y_train, x_test, y_test = _validate_arrays(
        x_train, y_train, x_test, y_test
    )
    y_train, y_test = _encode_labels(y_train, y_test)

    majority_count = Counter(y_test.tolist()).most_common(1)[0][1]
    majority = majority_count / len(y_test)
    linear = _linear_score(x_train, y_train, x_test, y_test)
    margin = linear - majority
    control_mean, control_std = _permutation_control(
        _linear_score,
        x_train,
        y_train,
        x_test,
        y_test,
        control_repeats,
    )

    result: dict[str, Any] = {
        "protocol": "EviCast Retrieval-Amenability Diagnosis",
        "protocol_version": EVICAST_PROTOCOL_VERSION,
        "name": name,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "feature_dim": int(x_train.shape[1]),
        "num_classes": int(len(np.unique(y_train))),
        "majority_baseline": float(majority),
        "linear_probe_score": float(linear),
        "amenability_margin": float(margin),
        "delta": EVICAST_MARGIN_THRESHOLD,
        "enable_rag": bool(margin > EVICAST_MARGIN_THRESHOLD),
        "control_linear_mean": control_mean,
        "control_linear_std": control_std,
        "selectivity_linear": float(linear - control_mean),
        "decision_uses_only_margin": True,
    }

    if run_nonlinear_audits:
        mlp = _mlp_score(x_train, y_train, x_test, y_test)
        mlp_control_mean, mlp_control_std = _permutation_control(
            _mlp_score,
            x_train,
            y_train,
            x_test,
            y_test,
            control_repeats,
        )
        result.update(
            {
                "knn_score": _knn_score(x_train, y_train, x_test, y_test),
                "mlp_score": mlp,
                "control_mlp_mean": mlp_control_mean,
                "control_mlp_std": mlp_control_std,
                "selectivity_mlp": float(mlp - mlp_control_mean),
            }
        )
    return result


def diagnose_retrieval_amenability_oof(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    name: str = "unnamed-task-key",
    outer_splits: int = 5,
    control_repeats: int = EVICAST_CONTROL_REPEATS,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deployable EviCast diagnosis using only calibration-library OOF predictions."""

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    if features.ndim != 2 or len(features) != len(labels) or not len(labels):
        raise ValueError("Expected a non-empty 2-D feature matrix aligned with labels")
    if len(np.unique(labels)) < 2:
        raise ValueError("EviCast requires at least two classes")
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(labels):
            raise ValueError("Group labels must align with calibration items")
    encoded, _ = _encode_labels(labels, labels)
    predictions, chosen_c = _nested_linear_oof_predictions(
        features,
        encoded,
        outer_splits=outer_splits,
        seed=EVICAST_SEED,
        groups=groups,
    )
    score = float(np.mean(predictions == encoded))
    majority = Counter(encoded.tolist()).most_common(1)[0][1] / len(encoded)

    rng = np.random.default_rng(EVICAST_SEED)
    controls = []
    for repeat in range(control_repeats):
        permuted = rng.permutation(encoded)
        control_predictions, _ = _nested_linear_oof_predictions(
            features,
            permuted,
            outer_splits=outer_splits,
            seed=EVICAST_SEED + repeat + 100,
            groups=groups,
        )
        controls.append(float(np.mean(control_predictions == permuted)))
    control_mean = float(np.mean(controls))
    margin = score - majority
    return {
        "protocol": "EviCast Retrieval-Amenability Diagnosis",
        "protocol_version": EVICAST_PROTOCOL_VERSION,
        "estimator": "calibration-only nested OOF",
        "name": name,
        "n_calibration": int(len(encoded)),
        "feature_dim": int(features.shape[1]),
        "num_classes": int(len(np.unique(encoded))),
        "majority_baseline": float(majority),
        "linear_probe_score": score,
        "amenability_margin": float(margin),
        "delta": EVICAST_MARGIN_THRESHOLD,
        "enable_rag": bool(margin > EVICAST_MARGIN_THRESHOLD),
        "control_linear_mean": control_mean,
        "control_linear_std": float(np.std(controls)),
        "selectivity_linear": float(score - control_mean),
        "outer_splits": int(len(_safe_splits(encoded, outer_splits, EVICAST_SEED, groups))),
        "group_disjoint": bool(groups is not None),
        "num_groups": int(len(np.unique(groups))) if groups is not None else None,
        "chosen_c_by_outer_fold": chosen_c,
        "decision_uses_only_margin": True,
        "final_query_labels_used": False,
    }


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    required = ("x_train", "y_train", "x_test", "y_test")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path} is missing arrays: {', '.join(missing)}")
    return tuple(data[key] for key in required)  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="NPZ with x_train/y_train/x_test/y_test")
    parser.add_argument("--name", default="unnamed-task-key")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-nonlinear-audits", action="store_true")
    args = parser.parse_args()

    result = diagnose_retrieval_amenability(
        *_load_npz(args.input),
        name=args.name,
        run_nonlinear_audits=not args.skip_nonlinear_audits,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
