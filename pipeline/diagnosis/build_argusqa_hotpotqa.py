"""Build the frozen HotpotQA ARGUS-QA calibration and final inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.public_io import public_path_label

CAL_DATA = ROOT / "data/argusqa_hotpotqa_calibration.json"
FINAL_DATA = ROOT / "data/argusqa_hotpotqa_final.json"
MANIFEST = ROOT / "data/argusqa_hotpotqa_manifest.json"
CAL_RETRIEVAL = ROOT / "cache/retrieval/argusqa_hotpotqa_calibration.json"
FINAL_RETRIEVAL = ROOT / "cache/retrieval/argusqa_hotpotqa_final.json"
SEED = 20260813
CAL_SIZE = 32
FINAL_SIZE = 256
K = 2


def stable_key(item_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{item_id}".encode()).hexdigest()


def eligible(row: dict) -> bool:
    titles = list(row["context"]["title"])
    gold = set(row["supporting_facts"]["title"])
    return len(titles) == 10 and len(set(titles)) == 10 and len(gold) == K and gold <= set(titles)


def allocate(groups: dict[str, list[dict]], total: int) -> dict[str, int]:
    population = sum(len(items) for items in groups.values())
    raw = {name: total * len(items) / population for name, items in groups.items()}
    quotas = {name: int(np.floor(value)) for name, value in raw.items()}
    for name in sorted(groups, key=lambda x: (raw[x] - quotas[x], x), reverse=True):
        if sum(quotas.values()) >= total:
            break
        quotas[name] += 1
    if sum(quotas.values()) != total:
        raise RuntimeError(f"Quota allocation failed: {quotas}")
    return quotas


def select(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[f"{row['type']}::{row['level']}"] .append(row)
    for items in groups.values():
        items.sort(key=lambda row: stable_key(row["id"]))
    cal_quota = allocate(groups, CAL_SIZE)
    cal, remaining = [], {}
    for name, items in groups.items():
        cal.extend(items[: cal_quota[name]])
        remaining[name] = items[cal_quota[name] :]
    final_quota = allocate(remaining, FINAL_SIZE)
    final = []
    for name, items in remaining.items():
        final.extend(items[: final_quota[name]])
    cal.sort(key=lambda row: stable_key(row["id"]))
    final.sort(key=lambda row: stable_key(row["id"]))
    return cal, final, {"calibration": cal_quota, "final": final_quota}


def paragraph_text(title: str, sentences: list[str]) -> str:
    return f"{title}. {''.join(sentences).strip()}"


def encode_selected(
    rows: list[dict], device: str, embedding_model: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_model, device=device)
    questions = [row["question"] for row in rows]
    documents = [
        paragraph_text(title, sentences)
        for row in rows
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])
    ]
    query_x = model.encode(
        questions,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    document_x = model.encode(
        documents,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    return query_x, list(document_x.reshape(len(rows), 10, -1))


def make_record(row: dict, query: np.ndarray, documents: np.ndarray, calibration: bool) -> tuple[dict, dict]:
    titles = list(row["context"]["title"])
    sentences = list(row["context"]["sentences"])
    texts = [paragraph_text(title, sent) for title, sent in zip(titles, sentences)]
    scores = documents @ query
    order = sorted(range(len(titles)), key=lambda index: (-float(scores[index]), index))
    actual = order[:K]
    base = {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "level": row["level"],
    }
    retrieval = {
        "id": row["id"],
        "actual": [
            {"title": titles[index], "text": texts[index], "similarity": float(scores[index])}
            for index in actual
        ],
    }
    if calibration:
        gold_titles = set(row["supporting_facts"]["title"])
        supportive = [index for index in order if titles[index] in gold_titles]
        misleading = [index for index in order if titles[index] not in gold_titles][:K]
        pairwise = []
        for positive in supportive:
            for negative in range(len(titles)):
                if titles[negative] in gold_titles:
                    continue
                pairwise.append(
                    float(scores[positive] > scores[negative])
                    + 0.5 * float(scores[positive] == scores[negative])
                )
        if len(supportive) != K or len(misleading) != K:
            raise RuntimeError(f"Invalid arms for {row['id']}")
        retrieval.update(
            {
                "supportive": [
                    {"title": titles[index], "text": texts[index], "similarity": float(scores[index])}
                    for index in supportive
                ],
                "misleading": [
                    {"title": titles[index], "text": texts[index], "similarity": float(scores[index])}
                    for index in misleading
                ],
                "actual_reliability": float(
                    np.mean([titles[index] in gold_titles for index in actual])
                ),
                "representation_auc": float(np.mean(pairwise)),
            }
        )
    return base, retrieval


def source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="HotpotQA Parquet file")
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="SentenceTransformer path or Hugging Face model identifier",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    raw = pq.read_table(args.source).to_pylist()
    pool = [row for row in raw if eligible(row)]
    calibration, final, quotas = select(pool)
    if set(row["id"] for row in calibration) & set(row["id"] for row in final):
        raise RuntimeError("Calibration/final overlap")

    all_rows = calibration + final
    query_x, document_x = encode_selected(all_rows, args.device, args.embedding_model)
    cal_records, cal_retrieval = [], {}
    final_records, final_retrieval = [], {}
    for index, row in enumerate(all_rows):
        is_cal = index < len(calibration)
        record, retrieval = make_record(row, query_x[index], document_x[index], is_cal)
        if is_cal:
            cal_records.append(record)
            cal_retrieval[row["id"]] = retrieval
        else:
            final_records.append(record)
            final_retrieval[row["id"]] = retrieval

    CAL_DATA.write_text(json.dumps(cal_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FINAL_DATA.write_text(json.dumps(final_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    CAL_RETRIEVAL.parent.mkdir(parents=True, exist_ok=True)
    CAL_RETRIEVAL.write_text(json.dumps(cal_retrieval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FINAL_RETRIEVAL.write_text(json.dumps(final_retrieval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    auc = np.asarray([item["representation_auc"] for item in cal_retrieval.values()])
    reliability = np.asarray([item["actual_reliability"] for item in cal_retrieval.values()])
    manifest = {
        "protocol": "ARGUS-QA Open-Ended Retrieval Diagnosis v1.0",
        "frozen_protocol": "ARGUS_QA_PROTOCOL_V1.md",
        "seed": SEED,
        "source": public_path_label(args.source),
        "source_sha256": source_sha256(args.source),
        "source_rows": len(raw),
        "eligible_rows": len(pool),
        "calibration_size": len(calibration),
        "final_size": len(final),
        "calibration_ids": [row["id"] for row in calibration],
        "final_ids": [row["id"] for row in final],
        "overlap": 0,
        "stratum_quotas": quotas,
        "calibration_distribution": dict(
            Counter(f"{row['type']}::{row['level']}" for row in calibration)
        ),
        "final_distribution": dict(Counter(f"{row['type']}::{row['level']}" for row in final)),
        "retriever": "local bge-m3, cosine, question-to-full-paragraph, top-2",
        "representation_auc": float(np.mean(auc)),
        "representation_margin": float(np.mean(auc) - 0.5),
        "actual_retrieval_reliability": float(np.mean(reliability)),
        "final_answers_or_supporting_facts_used_by_gate": False,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
