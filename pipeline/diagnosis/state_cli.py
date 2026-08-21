"""Command-line interface for interventional evidence-state diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pipeline.diagnosis.evidence_state import diagnose_retriever


def load_payload(path: Path) -> dict[str, Any]:
    """Load and validate the public JSON input schema."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"base_scores", "state_scores", "retriever_states", "representation_margin"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input JSON file")
    parser.add_argument("--output", type=Path, help="Optional output JSON file")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--margin-threshold", type=float, default=0.05)
    parser.add_argument("--bootstrap-repeats", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    payload = load_payload(args.input)
    result = diagnose_retriever(
        payload["base_scores"],
        payload["state_scores"],
        payload["retriever_states"],
        representation_margin=float(payload["representation_margin"]),
        strata=payload.get("strata"),
        margin_threshold=args.margin_threshold,
        confidence=args.confidence,
        repeats=args.bootstrap_repeats,
        seed=args.seed,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
