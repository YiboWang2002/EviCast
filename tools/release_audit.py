"""Fail when a release tree contains artifacts or sensitive local metadata."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


FORBIDDEN_DIRECTORIES = {
    "data",
    "model",
    "models",
    "cache",
    "outputs",
    "results",
    "logs",
    "checkpoints",
}
FORBIDDEN_SUFFIXES = {
    ".csv",
    ".jsonl",
    ".npy",
    ".npz",
    ".parquet",
    ".pt",
    ".pth",
    ".safetensors",
}
TEXT_SUFFIXES = {".md", ".py", ".sh", ".toml", ".txt", ".yaml", ".yml"}
SKIPPED_DIRECTORIES = {".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__"}
SENSITIVE_PATTERNS = {
    "local data path": re.compile(r"/(?:data\d*|home)/[^\s\"']+"),
    "private key": re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    "credential assignment": re.compile(
        r"(?i)(?:api[_-]?key|access[_-]?token|password|secret)\s*[=:]"
    ),
}
CJK_PATTERN = re.compile(r"[\u3400-\u9fff]")


def audit(root: Path) -> list[str]:
    """Return human-readable release violations."""

    violations: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in SKIPPED_DIRECTORIES for part in relative.parts):
            continue
        if path.is_dir():
            if path.name in FORBIDDEN_DIRECTORIES:
                violations.append(f"forbidden directory: {relative}")
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"forbidden artifact: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".env":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in SENSITIVE_PATTERNS.items():
            if pattern.search(text):
                violations.append(f"{name}: {relative}")
        if path.suffix.lower() in {".py", ".sh"} and CJK_PATTERN.search(text):
            violations.append(f"non-English code text: {relative}")
    return violations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    violations = audit(args.root.resolve())
    if violations:
        raise SystemExit("\n".join(violations))
    print("Release audit passed.")


if __name__ == "__main__":
    main()
