import numpy as np

from pipeline.diagnosis.evidence_state import diagnose_retriever, forecast_utility


def test_forecast_combines_state_response_and_retriever_distribution():
    base = np.zeros(8)
    controlled = {
        "N": np.zeros(8),
        "A": np.full(8, 0.4),
        "AB": np.full(8, 0.8),
    }
    states = np.array(["N", "N", "A", "A", "AB", "AB", "AB", "AB"])
    assert np.isclose(forecast_utility(base, controlled, states), 0.5)


def test_two_gate_rule_requires_margin_and_positive_lower_bound():
    base = np.zeros(40)
    controlled = {
        "N": np.full(40, -0.1),
        "A": np.full(40, 0.2),
        "AB": np.full(40, 0.5),
    }
    states = np.full(40, "AB")
    enabled = diagnose_retriever(
        base,
        controlled,
        states,
        representation_margin=0.2,
        repeats=200,
        seed=7,
    )
    assert enabled["enable_retrieval"] is True

    rejected = diagnose_retriever(
        base,
        controlled,
        states,
        representation_margin=0.01,
        repeats=200,
        seed=7,
    )
    assert rejected["representation_pass"] is False
    assert rejected["enable_retrieval"] is False
