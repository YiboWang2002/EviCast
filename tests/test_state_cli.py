import json

import pytest

from pipeline.diagnosis.state_cli import load_payload


def test_load_payload_accepts_public_schema(tmp_path) -> None:
    path = tmp_path / "input.json"
    payload = {
        "base_scores": [0.0, 1.0],
        "state_scores": {"N": [0.0, 1.0], "AB": [1.0, 1.0]},
        "retriever_states": ["N", "AB"],
        "representation_margin": 0.2,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_payload(path) == payload


def test_load_payload_rejects_missing_fields(tmp_path) -> None:
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"base_scores": [1.0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required fields"):
        load_payload(path)
