"""Build the frozen deployable HotpotQA retriever-configuration extension."""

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
PROTOCOL = "ARGUS Cross-Retriever Reuse — Deployable Configuration Extension v1.0"
RETRIEVERS = (
    "bge_title",
    "bge_lead",
    "bge_128",
    "bm25_title",
    "bm25_lead",
    "tfidf_title",
    "tfidf_lead",
    "rrf_bge_tfidf",
)
K = 2
TOKEN = re.compile(r"[a-z0-9]+")


def full_paragraph(title: str, sentences: list[str]) -> str:
    return f"{title}. {''.join(sentences).strip()}"


def lead_paragraph(title: str, sentences: list[str]) -> str:
    first = sentences[0].strip() if sentences else ""
    return f"{title}. {first}".strip()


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


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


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
    if args.split == "final":
        decision_path = ROOT / "outputs/diagnostics/argusqa_retriever_extension_decisions.json"
        if not decision_path.exists():
            raise RuntimeError("Extension decisions must be frozen before final cache construction")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected_ids = manifest[f"{args.split}_ids"]
    raw = {row["id"]: row for row in pq.read_table(args.source).to_pylist()}
    rows = [raw[key] for key in selected_ids]

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    questions = [row["question"] for row in rows]
    full_documents = [
        full_paragraph(title, sentences)
        for row in rows
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])
    ]
    title_documents = [title for row in rows for title in row["context"]["title"]]
    lead_documents = [
        lead_paragraph(title, sentences)
        for row in rows
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])
    ]
    query_x = encoder.encode(questions, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    full_x = encoder.encode(full_documents, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    title_x = encoder.encode(title_documents, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    lead_x = encoder.encode(lead_documents, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    full_x = full_x.reshape(len(rows), 10, -1)
    title_x = title_x.reshape(len(rows), 10, -1)
    lead_x = lead_x.reshape(len(rows), 10, -1)

    query_128 = normalize_rows(query_x[:, :128])
    full_128 = normalize_rows(full_x[:, :, :128])
    caches = {name: {} for name in RETRIEVERS}
    calibration = {name: {"auc": [], "reliability": []} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        titles = list(row["context"]["title"])
        full_texts = [
            full_paragraph(title, sentences)
            for title, sentences in zip(titles, row["context"]["sentences"])
        ]
        lead_texts = [
            lead_paragraph(title, sentences)
            for title, sentences in zip(titles, row["context"]["sentences"])
        ]
        gold_titles = set(row["supporting_facts"]["title"])
        supporting = {index for index, title in enumerate(titles) if title in gold_titles}
        bge_full = full_x[row_index] @ query_x[row_index]
        tfidf_full = tfidf_scores(row["question"], full_texts)
        score_map = {
            "bge_title": title_x[row_index] @ query_x[row_index],
            "bge_lead": lead_x[row_index] @ query_x[row_index],
            "bge_128": full_128[row_index] @ query_128[row_index],
            "bm25_title": bm25_scores(row["question"], titles),
            "bm25_lead": bm25_scores(row["question"], lead_texts),
            "tfidf_title": tfidf_scores(row["question"], titles),
            "tfidf_lead": tfidf_scores(row["question"], lead_texts),
            "rrf_bge_tfidf": rrf_scores(order(bge_full), order(tfidf_full)),
        }
        for name, scores in score_map.items():
            selected = order(scores)[:K]
            caches[name][row["id"]] = {
                "actual": [
                    {"title": titles[index], "text": full_texts[index], "similarity": float(scores[index])}
                    for index in selected
                ]
            }
            if args.split == "calibration":
                calibration[name]["auc"].append(pairwise_auc(scores, supporting))
                calibration[name]["reliability"].append(
                    float(np.mean([index in supporting for index in selected]))
                )

    output_dir = ROOT / "cache/retrieval/argusqa_retriever_extension"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, cache in caches.items():
        path = output_dir / f"{args.split}_{name}.json"
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.split == "calibration":
        diagnostics = {
            "protocol": PROTOCOL,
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
        path = ROOT / "outputs/diagnostics/argusqa_retriever_extension_keys.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    else:
        audit = {
            "protocol": PROTOCOL,
            "num_final": len(rows),
            "calibration_decisions_already_recorded": True,
            "decision_file": "outputs/diagnostics/argusqa_retriever_extension_decisions.json",
            "final_supporting_annotations_used": False,
        }
        path = ROOT / "outputs/diagnostics/argusqa_retriever_extension_final_build_audit.json"
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
