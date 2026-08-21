import numpy as np

from pipeline.diagnosis.retrieval_amenability import (
    EVICAST_MARGIN_THRESHOLD,
    diagnose_retrieval_amenability,
    diagnose_retrieval_amenability_oof,
)


def test_signal_key_enables_rag():
    rng = np.random.default_rng(7)
    y_train = np.array([0, 1] * 60)
    y_test = np.array([0, 1] * 30)
    x_train = y_train[:, None] * 4.0 + rng.normal(0, 0.2, (len(y_train), 4))
    x_test = y_test[:, None] * 4.0 + rng.normal(0, 0.2, (len(y_test), 4))
    result = diagnose_retrieval_amenability(
        x_train,
        y_train,
        x_test,
        y_test,
        run_nonlinear_audits=False,
        control_repeats=3,
    )
    assert result["amenability_margin"] > EVICAST_MARGIN_THRESHOLD
    assert result["enable_rag"] is True


def test_constant_key_disables_rag():
    y_train = np.array([0, 1] * 60)
    y_test = np.array([0, 1] * 30)
    x_train = np.zeros((len(y_train), 4), dtype=np.float32)
    x_test = np.zeros((len(y_test), 4), dtype=np.float32)
    result = diagnose_retrieval_amenability(
        x_train,
        y_train,
        x_test,
        y_test,
        run_nonlinear_audits=False,
        control_repeats=3,
    )
    assert result["amenability_margin"] <= EVICAST_MARGIN_THRESHOLD
    assert result["enable_rag"] is False


def test_oof_diagnosis_uses_calibration_only():
    rng = np.random.default_rng(11)
    labels = np.array([0, 1] * 50)
    features = labels[:, None] * 3.0 + rng.normal(0, 0.25, (len(labels), 3))
    result = diagnose_retrieval_amenability_oof(
        features,
        labels,
        outer_splits=5,
        control_repeats=2,
    )
    assert result["enable_rag"] is True
    assert result["final_query_labels_used"] is False


def test_oof_diagnosis_supports_group_disjoint_folds():
    rng = np.random.default_rng(17)
    groups = np.repeat(np.arange(10), 10)
    labels = np.tile(np.array([0, 1]), 50)
    features = labels[:, None] * 3.0 + rng.normal(0, 0.25, (len(labels), 3))
    result = diagnose_retrieval_amenability_oof(
        features,
        labels,
        groups=groups,
        outer_splits=5,
        control_repeats=2,
    )
    assert result["enable_rag"] is True
    assert result["group_disjoint"] is True
    assert result["num_groups"] == 10
