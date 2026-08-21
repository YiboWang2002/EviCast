from tools.release_audit import audit


def test_audit_accepts_clean_source_tree(tmp_path) -> None:
    source = tmp_path / "module.py"
    source.write_text('"""Public module."""\n', encoding="utf-8")
    assert audit(tmp_path) == []


def test_audit_rejects_results_and_local_paths(tmp_path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    source = tmp_path / "module.py"
    private_path = "/" + "home/private/model"
    source.write_text(f'MODEL = "{private_path}"\n', encoding="utf-8")
    violations = audit(tmp_path)
    assert any("forbidden directory" in violation for violation in violations)
    assert any("local data path" in violation for violation in violations)
