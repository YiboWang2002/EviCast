from pathlib import Path

from pipeline.public_io import public_path_label


def test_absolute_path_is_reduced_to_public_label() -> None:
    assert public_path_label(Path("/private/checkpoints/model-name")) == "model-name"


def test_public_model_identifier_is_preserved() -> None:
    assert public_path_label("organization/model-name") == "organization/model-name"
