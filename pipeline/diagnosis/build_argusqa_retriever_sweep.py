"""Build pre-registered HotpotQA multi-retriever caches for calibration or final."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/argusqa_hotpotqa_manifest.json"
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf", "oracle", "anti_bge")
K = 2
TOKEN = re.compile(r"[a-z0-9]+")


def paragraph(title: str, sentences: list[str]) -> str:
    return f"{title}. {''.join(sentences).strip()}"


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    doc_tokens = [tokens(document) for document in documents]
    query_tokens = tokens(query)
    lengths = np.asarray([len(value) for value in doc_tokens], dtype=float)
    average_length = float(np.mean(lengths)) or 1.0
    frequencies = [Counter(value) for value in doc_tokens]
    scores = np.zeros(len(documents), dtype=float)
    for term in set(query_tokens):
        document_frequency = sum(term in frequency for frequency in frequencies)
        inverse = math.log(1.0 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
        for index, frequency in enumerate(frequencies):
            count = frequency[term]
            denominator = count + k1 * (1.0 - b + b * lengths[index] / average_length)
            if denominator:
                scores[index] += inverse * count * (k1 + 1.0) / denominator
    return scores


def tfidf_scores(query: str, documents: list[str]) -> np.ndarray:
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    document_x = vectorizer.fit_transform(documents)
    query_x = vectorizer.transform([query])
    return (document_x @ query_x.T).toarray().reshape(-1)


def order(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


def rrf_scores(first: list[int], second: list[int], constant: int = 60) -> np.ndarray:
    ranks_first = {index: rank for rank, index in enumerate(first, 1)}
    ranks_second = {index: rank for rank, index in enumerate(second, 1)}
    return np.asarray(
        [1.0 / (constant + ranks_first[index]) + 1.0 / (constant + ranks_second[index]) for index in range(len(first))]
    )


def pairwise_auc(scores: np.ndarray, supporting: set[int]) -> float:
    comparisons = []
    for positive in supporting:
        for negative in range(len(scores)):
            if negative in supporting:
                continue
            comparisons.append(float(scores[positive] > scores[negative]) + 0.5 * float(scores[positive] == scores[negative]))
    return float(np.mean(comparisons))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["calibration", "final"], required=True)
    parser.add_argument("--source", type=Path, required=True, help="HotpotQA Parquet file")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="SentenceTransformer path or Hugging Face model identifier",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.split == "final":
        decision_path = ROOT / "outputs/diagnostics/argusqa_retriever_reuse_decisions.json"
        if not decision_path.exists():
            raise RuntimeError("Calibration decisions must be recorded before building final controls")
    selected_ids = manifest[f"{args.split}_ids"]
    raw = {row["id"]: row for row in pq.read_table(args.source).to_pylist()}
    rows = [raw[key] for key in selected_ids]

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    questions = [row["question"] for row in rows]
    all_documents = [
        paragraph(title, sentences)
        for row in rows
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])
    ]
    query_x = encoder.encode(questions, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    document_x = encoder.encode(all_documents, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    document_x = document_x.reshape(len(rows), 10, -1)

    caches = {name: {} for name in RETRIEVERS}
    calibration = {name: {"auc": [], "reliability": []} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        titles = list(row["context"]["title"])
        texts = [
            paragraph(title, sentences)
            for title, sentences in zip(titles, row["context"]["sentences"])
        ]
        gold_titles = set(row["supporting_facts"]["title"])
        supporting = {index for index, title in enumerate(titles) if title in gold_titles}
        bge = document_x[row_index] @ query_x[row_index]
        bm25 = bm25_scores(row["question"], texts)
        tfidf = tfidf_scores(row["question"], texts)
        rrf = rrf_scores(order(bge), order(bm25))
        # Preserve BGE order within each controlled group so calibration oracle
        # and anti-BGE prompts exactly match the frozen supportive/misleading arms.
        oracle = np.asarray(
            [100.0 + float(bge[index]) if index in supporting else float(bge[index]) for index in range(10)]
        )
        anti = np.asarray([float(bge[index]) if index not in supporting else -1e9 for index in range(10)])
        score_map = {
            "bge": bge,
            "bm25": bm25,
            "tfidf": tfidf,
            "rrf": rrf,
            "oracle": oracle,
            "anti_bge": anti,
        }
        for name, scores in score_map.items():
            selected = order(scores)[:K]
            caches[name][row["id"]] = {
                "actual": [
                    {"title": titles[index], "text": texts[index], "similarity": float(scores[index])}
                    for index in selected
                ]
            }
            if args.split == "calibration":
                calibration[name]["auc"].append(pairwise_auc(scores, supporting))
                calibration[name]["reliability"].append(
                    float(np.mean([index in supporting for index in selected]))
                )

    output_dir = ROOT / "cache/retrieval/argusqa_retriever_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, cache in caches.items():
        path = output_dir / f"{args.split}_{name}.json"
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.split == "calibration":
        diagnostics = {
            "protocol": "ARGUS Cross-Retriever Reuse — Necessity Protocol v1.0",
            "num_calibration": len(rows),
            "retrievers": {
                name: {
                    "representation_auc_by_item": values["auc"],
                    "representation_auc": float(np.mean(values["auc"])),
                    "representation_margin": float(np.mean(values["auc"]) - 0.5),
                    "reliability_by_item": values["reliability"],
                    "retrieval_reliability": float(np.mean(values["reliability"])),
                }
                for name, values in calibration.items()
            },
            "final_annotations_used": False,
        }
        path = ROOT / "outputs/diagnostics/argusqa_retriever_sweep_keys.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    else:
        audit = {
            "protocol": "ARGUS Cross-Retriever Reuse — Necessity Protocol v1.0",
            "num_final": len(rows),
            "calibration_decisions_already_recorded": True,
            "decision_file": "outputs/diagnostics/argusqa_retriever_reuse_decisions.json",
            "final_supporting_annotations_used_only_to_construct_control_ceiling_and_negative": True,
        }
        path = ROOT / "outputs/diagnostics/argusqa_retriever_sweep_final_build_audit.json"
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
