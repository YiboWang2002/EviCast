"""Build frozen MuSiQue calibration/final data and multi-retriever caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from pipeline.public_io import public_path_label


ROOT = Path(__file__).resolve().parents[2]
CAL_DATA = ROOT / "data/argusqa_musique_calibration.json"
FINAL_DATA = ROOT / "data/argusqa_musique_final.json"
MANIFEST = ROOT / "data/argusqa_musique_manifest.json"
CACHE_DIR = ROOT / "cache/retrieval/argusqa_musique"
KEYS = ROOT / "outputs/diagnostics/argusqa_musique_retriever_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/argusqa_musique_decisions.json"
PROTOCOL = "ARGUS-MuSiQue Cross-Dataset Utility Validation Protocol v1.1"
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf")
SEED = 20260814
CAL_SIZE = 32
FINAL_SIZE = 256
K = 2
TOKEN = re.compile(r"[a-z0-9]+")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_key(item_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{item_id}".encode()).hexdigest()


def read_source(source: Path) -> list[dict]:
    with source.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def supporting_count(row: dict) -> int:
    return sum(bool(paragraph["is_supporting"]) for paragraph in row["paragraphs"])


def eligible(row: dict) -> bool:
    paragraphs = row.get("paragraphs", [])
    indices = [paragraph.get("idx") for paragraph in paragraphs]
    support = supporting_count(row)
    return bool(
        row.get("answerable")
        and row.get("id")
        and row.get("question", "").strip()
        and row.get("answer", "").strip()
        and 2 <= support <= 4
        and len(paragraphs) - support >= K
        and len(indices) == len(set(indices))
        and all(paragraph.get("title", "").strip() and paragraph.get("paragraph_text", "").strip() for paragraph in paragraphs)
    )


def allocate(groups: dict[str, list[dict]], total: int) -> dict[str, int]:
    population = sum(len(items) for items in groups.values())
    raw = {name: total * len(items) / population for name, items in groups.items()}
    quotas = {name: int(np.floor(value)) for name, value in raw.items()}
    for name in sorted(groups, key=lambda value: (raw[value] - quotas[value], value), reverse=True):
        if sum(quotas.values()) >= total:
            break
        quotas[name] += 1
    if sum(quotas.values()) != total:
        raise RuntimeError(f"Quota allocation failed: {quotas}")
    return quotas


def select(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(supporting_count(row))].append(row)
    for items in groups.values():
        items.sort(key=lambda row: stable_key(row["id"]))
    cal_quota = allocate(groups, CAL_SIZE)
    calibration, remaining = [], {}
    for name, items in groups.items():
        calibration.extend(items[: cal_quota[name]])
        remaining[name] = items[cal_quota[name] :]
    final_quota = allocate(remaining, FINAL_SIZE)
    final = []
    for name, items in remaining.items():
        final.extend(items[: final_quota[name]])
    calibration.sort(key=lambda row: stable_key(row["id"]))
    final.sort(key=lambda row: stable_key(row["id"]))
    return calibration, final, {"calibration": cal_quota, "final": final_quota}


def paragraph_text(paragraph: dict) -> str:
    return f"{paragraph['title']}. {paragraph['paragraph_text'].strip()}"


def record(row: dict) -> dict:
    hops = supporting_count(row)
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "answer_aliases": row.get("answer_aliases", []),
        "type": f"{hops}hop",
        "level": "answerable",
        "hop_count": hops,
    }


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    doc_tokens = [tokens(document) for document in documents]
    lengths = np.asarray([len(value) for value in doc_tokens], dtype=float)
    average_length = float(np.mean(lengths)) or 1.0
    frequencies = [Counter(value) for value in doc_tokens]
    scores = np.zeros(len(documents), dtype=float)
    for term in set(tokens(query)):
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
    rank_first = {index: rank for rank, index in enumerate(first, 1)}
    rank_second = {index: rank for rank, index in enumerate(second, 1)}
    return np.asarray([
        1.0 / (constant + rank_first[index]) + 1.0 / (constant + rank_second[index])
        for index in range(len(first))
    ])


def pairwise_auc(scores: np.ndarray, supporting: set[int]) -> float:
    comparisons = []
    for positive in supporting:
        for negative in range(len(scores)):
            if negative in supporting:
                continue
            comparisons.append(float(scores[positive] > scores[negative]) + 0.5 * float(scores[positive] == scores[negative]))
    return float(np.mean(comparisons))


def write_selection(
    raw: list[dict], source: Path, archive: Path | None
) -> tuple[list[dict], list[dict], dict]:
    pool = [row for row in raw if eligible(row)]
    calibration, final, quotas = select(pool)
    if {row["id"] for row in calibration} & {row["id"] for row in final}:
        raise RuntimeError("Calibration/final overlap")
    CAL_DATA.write_text(json.dumps([record(row) for row in calibration], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FINAL_DATA.write_text(json.dumps([record(row) for row in final], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "protocol": PROTOCOL,
        "frozen_protocol": "ARGUS_MUSIQUE_PROTOCOL_V1.md",
        "seed": SEED,
        "source": public_path_label(source),
        "source_sha256": sha256(source),
        "archive_sha256": sha256(archive) if archive is not None else None,
        "source_rows": len(raw),
        "eligible_rows": len(pool),
        "calibration_size": len(calibration),
        "final_size": len(final),
        "calibration_ids": [row["id"] for row in calibration],
        "final_ids": [row["id"] for row in final],
        "overlap": 0,
        "stratum_quotas": quotas,
        "evidence_budget": K,
        "final_support_count_used_to_set_retrieval_depth": False,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return calibration, final, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["calibration", "final"], required=True)
    parser.add_argument("--source", type=Path, required=True, help="MuSiQue JSONL file")
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional original archive recorded in the reproducibility manifest",
    )
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="SentenceTransformer path or Hugging Face model identifier",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    raw = read_source(args.source)
    if args.split == "calibration":
        calibration, _, manifest = write_selection(raw, args.source, args.archive)
        rows = calibration
    else:
        if not DECISIONS.exists():
            raise RuntimeError("MuSiQue decisions must be frozen before final cache construction")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        by_id = {row["id"]: row for row in raw}
        rows = [by_id[item_id] for item_id in manifest["final_ids"]]

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    questions = [row["question"] for row in rows]
    document_lists = [[paragraph_text(paragraph) for paragraph in row["paragraphs"]] for row in rows]
    query_x = encoder.encode(questions, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    flat_document_x = encoder.encode(
        [document for documents in document_lists for document in documents],
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    document_x = []
    offset = 0
    for documents in document_lists:
        document_x.append(flat_document_x[offset : offset + len(documents)])
        offset += len(documents)
    if offset != len(flat_document_x):
        raise RuntimeError("MuSiQue paragraph embedding offsets are not aligned")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    caches = {name: {} for name in RETRIEVERS}
    shared = {}
    diagnostics = {name: {"auc": [], "reliability": []} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        paragraphs = row["paragraphs"]
        documents = document_lists[row_index]
        supporting = {index for index, paragraph in enumerate(paragraphs) if paragraph["is_supporting"]}
        bge = document_x[row_index] @ query_x[row_index]
        bm25 = bm25_scores(row["question"], documents)
        tfidf = tfidf_scores(row["question"], documents)
        rrf = rrf_scores(order(bge), order(bm25))
        score_map = {"bge": bge, "bm25": bm25, "tfidf": tfidf, "rrf": rrf}
        for name, scores in score_map.items():
            selected = order(scores)[:K]
            caches[name][row["id"]] = {
                "actual": [
                    {
                        "title": paragraphs[index]["title"],
                        "paragraph_idx": paragraphs[index]["idx"],
                        "text": documents[index],
                        "similarity": float(scores[index]),
                    }
                    for index in selected
                ]
            }
            if args.split == "calibration":
                diagnostics[name]["auc"].append(pairwise_auc(scores, supporting))
                diagnostics[name]["reliability"].append(float(np.mean([index in supporting for index in selected])))
        if args.split == "calibration":
            bge_order = order(bge)
            supportive = [index for index in bge_order if index in supporting][:K]
            misleading = [index for index in bge_order if index not in supporting][:K]
            if len(supportive) != K or len(misleading) != K:
                raise RuntimeError(f"Invalid intervention arms for {row['id']}")
            shared[row["id"]] = {
                arm: [
                    {
                        "title": paragraphs[index]["title"],
                        "paragraph_idx": paragraphs[index]["idx"],
                        "text": documents[index],
                        "similarity": float(bge[index]),
                    }
                    for index in selected
                ]
                for arm, selected in {"supportive": supportive, "misleading": misleading}.items()
            }

    for name, cache in caches.items():
        path = CACHE_DIR / f"{args.split}_{name}.json"
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.split == "calibration":
        (CACHE_DIR / "calibration_shared.json").write_text(
            json.dumps(shared, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        payload = {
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
                for name, values in diagnostics.items()
            },
            "final_annotations_used": False,
        }
        KEYS.parent.mkdir(parents=True, exist_ok=True)
        KEYS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["candidate_count_distribution"] = dict(Counter(len(row["paragraphs"]) for row in rows))
        manifest["retrievers"] = list(RETRIEVERS)
        MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"manifest": manifest, "diagnostics": payload}, ensure_ascii=False, indent=2))
    else:
        audit = {
            "protocol": PROTOCOL,
            "num_final": len(rows),
            "calibration_decisions_already_recorded": True,
            "decision_file": str(DECISIONS.relative_to(ROOT)),
            "final_support_annotations_used_to_set_retrieval_depth": False,
            "fixed_top_k": K,
        }
        path = ROOT / "outputs/diagnostics/argusqa_musique_final_build_audit.json"
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
