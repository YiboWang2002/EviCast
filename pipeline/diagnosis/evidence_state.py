"""Reusable interventional evidence-state diagnosis used by EviCast.

The module contains no dataset, model, or filesystem assumptions.  It accepts
per-example scores from a no-retrieval arm and controlled evidence-state arms,
then combines the measured generator response with a retriever's state labels.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np


DEFAULT_MARGIN_THRESHOLD = 0.05
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP_REPEATS = 10_000


def _as_scores(values: Sequence[float], *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value")
    return array


def _validate_inputs(
    base_scores: Sequence[float],
    state_scores: Mapping[Hashable, Sequence[float]],
    retriever_states: Sequence[Hashable],
    strata: Sequence[Hashable] | None,
) -> tuple[np.ndarray, dict[Hashable, np.ndarray], np.ndarray, np.ndarray]:
    base = _as_scores(base_scores, name="base_scores")
    if not state_scores:
        raise ValueError("state_scores must contain at least one evidence state")
    scores = {
        state: _as_scores(values, name=f"state_scores[{state!r}]")
        for state, values in state_scores.items()
    }
    if any(len(values) != len(base) for values in scores.values()):
        raise ValueError("All controlled state scores must align with base_scores")
    states = np.asarray(retriever_states, dtype=object)
    if states.ndim != 1 or len(states) != len(base):
        raise ValueError("retriever_states must align with base_scores")
    unknown = set(states.tolist()) - set(scores)
    if unknown:
        raise ValueError(f"Retriever produced unknown evidence states: {sorted(map(str, unknown))}")
    if strata is None:
        groups = np.full(len(base), "all", dtype=object)
    else:
        groups = np.asarray(strata, dtype=object)
        if groups.ndim != 1 or len(groups) != len(base):
            raise ValueError("strata must align with base_scores")
    return base, scores, states, groups


def _group_indices(strata: np.ndarray) -> dict[Hashable, np.ndarray]:
    return {
        label: np.flatnonzero(strata == label)
        for label in dict.fromkeys(strata.tolist())
    }


def response_profile(
    base_scores: Sequence[float],
    state_scores: Mapping[Hashable, Sequence[float]],
    *,
    strata: Sequence[Hashable] | None = None,
) -> dict[str, dict[str, float]]:
    """Measure the generator's mean gain for every stratum and evidence state."""

    first_state = next(iter(state_scores))
    placeholder_states = [first_state] * len(base_scores)
    base, scores, _, groups = _validate_inputs(
        base_scores, state_scores, placeholder_states, strata
    )
    deltas = {state: values - base for state, values in scores.items()}
    return {
        str(group): {
            str(state): float(np.mean(delta[indices]))
            for state, delta in deltas.items()
        }
        for group, indices in _group_indices(groups).items()
    }


def state_distribution(
    retriever_states: Sequence[Hashable],
    *,
    strata: Sequence[Hashable] | None = None,
) -> dict[str, dict[str, float]]:
    """Estimate a retriever's conditional evidence-state distribution."""

    states = np.asarray(retriever_states, dtype=object)
    if states.ndim != 1 or not len(states):
        raise ValueError("retriever_states must be a non-empty one-dimensional sequence")
    groups = np.full(len(states), "all", dtype=object) if strata is None else np.asarray(strata, dtype=object)
    if groups.ndim != 1 or len(groups) != len(states):
        raise ValueError("strata must align with retriever_states")
    labels = list(dict.fromkeys(states.tolist()))
    return {
        str(group): {
            str(state): float(np.mean(states[indices] == state))
            for state in labels
        }
        for group, indices in _group_indices(groups).items()
    }


def forecast_utility(
    base_scores: Sequence[float],
    state_scores: Mapping[Hashable, Sequence[float]],
    retriever_states: Sequence[Hashable],
    *,
    strata: Sequence[Hashable] | None = None,
) -> float:
    """Combine generator responses and retriever state probabilities."""

    base, scores, states, groups = _validate_inputs(
        base_scores, state_scores, retriever_states, strata
    )
    deltas = {state: values - base for state, values in scores.items()}
    estimate = 0.0
    for indices in _group_indices(groups).values():
        conditional = sum(
            float(np.mean(states[indices] == state))
            * float(np.mean(delta[indices]))
            for state, delta in deltas.items()
        )
        estimate += len(indices) / len(base) * conditional
    return float(estimate)


def bootstrap_forecast(
    base_scores: Sequence[float],
    state_scores: Mapping[Hashable, Sequence[float]],
    retriever_states: Sequence[Hashable],
    *,
    strata: Sequence[Hashable] | None = None,
    repeats: int = DEFAULT_BOOTSTRAP_REPEATS,
    seed: int = 0,
) -> np.ndarray:
    """Return paired, stratified bootstrap draws of forecast utility."""

    if repeats < 1:
        raise ValueError("repeats must be positive")
    base, scores, states, groups = _validate_inputs(
        base_scores, state_scores, retriever_states, strata
    )
    deltas = {state: values - base for state, values in scores.items()}
    group_indices = _group_indices(groups)
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats, dtype=float)
    for repeat in range(repeats):
        value = 0.0
        for indices in group_indices.values():
            selected = rng.choice(indices, len(indices), replace=True)
            conditional = sum(
                float(np.mean(states[selected] == state))
                * float(np.mean(delta[selected]))
                for state, delta in deltas.items()
            )
            value += len(indices) / len(base) * conditional
        draws[repeat] = value
    return draws


def diagnose_retriever(
    base_scores: Sequence[float],
    state_scores: Mapping[Hashable, Sequence[float]],
    retriever_states: Sequence[Hashable],
    *,
    representation_margin: float,
    strata: Sequence[Hashable] | None = None,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    confidence: float = DEFAULT_CONFIDENCE,
    repeats: int = DEFAULT_BOOTSTRAP_REPEATS,
    seed: int = 0,
) -> dict[str, Any]:
    """Forecast net utility and apply EviCast's frozen two-gate rule."""

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    point = forecast_utility(
        base_scores, state_scores, retriever_states, strata=strata
    )
    draws = bootstrap_forecast(
        base_scores,
        state_scores,
        retriever_states,
        strata=strata,
        repeats=repeats,
        seed=seed,
    )
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(draws, [tail, 1.0 - tail])
    representation_pass = float(representation_margin) > float(margin_threshold)
    utility_pass = float(lower) > 0.0
    return {
        "protocol": "EviCast interventional evidence-state diagnosis",
        "num_calibration": int(len(base_scores)),
        "response_profile": response_profile(base_scores, state_scores, strata=strata),
        "state_distribution": state_distribution(retriever_states, strata=strata),
        "representation_margin": float(representation_margin),
        "margin_threshold": float(margin_threshold),
        "predicted_utility": point,
        "confidence": float(confidence),
        "utility_interval": [float(lower), float(upper)],
        "utility_lower_bound": float(lower),
        "representation_pass": representation_pass,
        "utility_pass": utility_pass,
        "enable_retrieval": bool(representation_pass and utility_pass),
    }
