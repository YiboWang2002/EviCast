"""Build frozen topology-aware MuSiQue v4 data, interventions, and caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.diagnosis.build_argusqa_musique import (
    K,
    allocate,
    bm25_scores,
    eligible,
    order,
    pairwise_auc,
    paragraph_text,
    read_source,
    record,
    rrf_scores,
    sha256,
    supporting_count,
    tfidf_scores,
)
from pipeline.public_io import public_path_label


ROOT = Path(__file__).resolve().parents[2]
OLD_MANIFEST = ROOT / "data/argusqa_musique_manifest.json"
V3_MANIFEST = ROOT / "data/argusqa_musique_v3_manifest.json"
CAL_DATA = ROOT / "data/argusqa_musique_v4_calibration.json"
FINAL_DATA = ROOT / "data/argusqa_musique_v4_final.json"
MANIFEST = ROOT / "data/argusqa_musique_v4_manifest.json"
CACHE_DIR = ROOT / "cache/retrieval/argusqa_musique_v4"
KEYS = ROOT / "outputs/diagnostics/argusqa_musique_v4_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/argusqa_musique_v4_decisions.json"
PROTOCOL = "ARGUS-MuSiQue v4 Topology-Aware Cross-Generator Protocol"
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf")
SEED = 20260817
CAL_SIZE = 128
FINAL_SIZE = 512


def stable_key(item_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{item_id}".encode()).hexdigest()


def select_new(raw: list[dict], excluded: set[str]) -> tuple[list[dict], list[dict], dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in raw:
        if eligible(row) and row["id"] not in excluded:
            groups[str(supporting_count(row))].append(row)
    for rows in groups.values():
        rows.sort(key=lambda row: stable_key(row["id"]))
    cal_quota = allocate(groups, CAL_SIZE)
    calibration, remaining = [], {}
    for hop, rows in groups.items():
        calibration.extend(rows[: cal_quota[hop]])
        remaining[hop] = rows[cal_quota[hop] :]
    final_quota = allocate(remaining, FINAL_SIZE)
    final = [row for hop, rows in remaining.items() for row in rows[: final_quota[hop]]]
    calibration.sort(key=lambda row: stable_key(row["id"]))
    final.sort(key=lambda row: stable_key(row["id"]))
    if len(calibration) != CAL_SIZE or len(final) != FINAL_SIZE:
        raise RuntimeError("V4 split size mismatch")
    if set(row["id"] for row in calibration) & (set(row["id"] for row in final) | excluded):
        raise RuntimeError("V4 calibration overlap")
    if set(row["id"] for row in final) & excluded:
        raise RuntimeError("V4 final overlap")
    return calibration, final, {"calibration": cal_quota, "final": final_quota}


def freeze_selection(
    raw: list[dict],
    source: Path,
    archive: Path | None,
    prior_manifest: Path,
    v3_manifest: Path,
) -> tuple[list[dict], list[dict], dict]:
    old = json.loads(prior_manifest.read_text(encoding="utf-8"))
    v3 = json.loads(v3_manifest.read_text(encoding="utf-8"))
    excluded = set(old["calibration_ids"]) | set(old["final_ids"]) | set(v3["prospective_final_ids"])
    if len(excluded) != 544:
        raise RuntimeError(f"Expected 544 unique development IDs, found {len(excluded)}")
    calibration, final, quotas = select_new(raw, excluded)
    CAL_DATA.write_text(json.dumps([record(row) for row in calibration], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FINAL_DATA.write_text(json.dumps([record(row) for row in final], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "protocol": PROTOCOL,
        "frozen_protocol": "ARGUS_MUSIQUE_V4_TOPOLOGY_PROTOCOL.md",
        "development_disclosure": "specified after Qwen/Phi count-state results and role audit",
        "seed": SEED,
        "source": public_path_label(source),
        "source_sha256": sha256(source),
        "archive_sha256": sha256(archive) if archive is not None else None,
        "prior_ids_excluded": len(excluded),
        "calibration_ids": [row["id"] for row in calibration],
        "final_ids": [row["id"] for row in final],
        "calibration_size": len(calibration),
        "final_size": len(final),
        "stratum_quotas": quotas,
        "all_overlaps": 0,
        "fixed_top_k": K,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return calibration, final, manifest


def encode(
    rows: list[dict], device: str, embedding_model: str
) -> tuple[list[list[str]], list[np.ndarray], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(embedding_model, device=device)
    documents = [[paragraph_text(paragraph) for paragraph in row["paragraphs"]] for row in rows]
    queries = encoder.encode([row["question"] for row in rows], batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    flat = encoder.encode(
        [text for item in documents for text in item], batch_size=16, normalize_embeddings=True, convert_to_numpy=True
    )
    embeddings, offset = [], 0
    for item in documents:
        embeddings.append(flat[offset : offset + len(item)])
        offset += len(item)
    if offset != len(flat):
        raise RuntimeError("V4 embedding offsets are not aligned")
    return documents, embeddings, queries


def passage(row: dict, documents: list[str], scores: np.ndarray, position: int) -> dict:
    paragraph = row["paragraphs"][position]
    return {
        "title": paragraph["title"],
        "paragraph_idx": paragraph["idx"],
        "text": documents[position],
        "similarity": float(scores[position]),
    }


def topology(row: dict, paragraph_indices: list[int]) -> str:
    decomposition = row["question_decomposition"]
    terminal = decomposition[-1]["paragraph_support_idx"]
    bridges = {part["paragraph_support_idx"] for part in decomposition[:-1]}
    if terminal not in paragraph_indices:
        return "N"
    return "AB" if any(index in bridges for index in paragraph_indices) else "A"


def build_calibration(
    rows: list[dict], device: str, embedding_model: str, manifest: dict
) -> None:
    documents_by_item, embeddings, queries = encode(rows, device, embedding_model)
    caches = {name: {} for name in RETRIEVERS}
    controlled = {}
    diagnostics = {name: {"auc": [], "count_state": [], "topology_state": []} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        paragraphs, documents = row["paragraphs"], documents_by_item[row_index]
        bge = embeddings[row_index] @ queries[row_index]
        bm25 = bm25_scores(row["question"], documents)
        tfidf = tfidf_scores(row["question"], documents)
        scores_by_name = {"bge": bge, "bm25": bm25, "tfidf": tfidf, "rrf": rrf_scores(order(bge), order(bm25))}
        support_positions = {index for index, paragraph in enumerate(paragraphs) if paragraph["is_supporting"]}
        support_indices = {paragraphs[index]["idx"] for index in support_positions}
        index_to_position = {paragraph["idx"]: index for index, paragraph in enumerate(paragraphs)}
        decomposition = row["question_decomposition"]
        terminal = index_to_position[decomposition[-1]["paragraph_support_idx"]]
        bridges = {index_to_position[part["paragraph_support_idx"]] for part in decomposition[:-1]}
        ranking = order(bge)
        distractors = [index for index in ranking if index not in support_positions]
        bridge_ranked = [index for index in ranking if index in bridges]
        support_ranked = [index for index in ranking if index in support_positions]

        no_answer = (bridge_ranked + distractors)[:K]
        arms = {
            "misleading": distractors[:K],
            "partial": [support_ranked[0], distractors[0]],
            "supportive": support_ranked[:K],
            "no_answer": no_answer,
            "answer_only": [terminal, distractors[0]],
            "answer_bridge": [terminal, bridge_ranked[0]],
        }
        for arm, selected in arms.items():
            if len(set(selected)) != K:
                raise RuntimeError(f"Invalid {arm} intervention for {row['id']}")
            selected = sorted(selected, key=lambda index: (-float(bge[index]), index))
            arms[arm] = selected
        controlled[row["id"]] = {
            arm: [passage(row, documents, bge, position) for position in selected]
            for arm, selected in arms.items()
        }

        for name, scores in scores_by_name.items():
            selected = order(scores)[:K]
            caches[name][row["id"]] = {
                "actual": [passage(row, documents, scores, position) for position in selected]
            }
            paragraph_indices = [paragraphs[position]["idx"] for position in selected]
            diagnostics[name]["auc"].append(pairwise_auc(scores, support_positions))
            diagnostics[name]["count_state"].append(sum(index in support_indices for index in paragraph_indices))
            diagnostics[name]["topology_state"].append(topology(row, paragraph_indices))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "calibration_shared.json").write_text(json.dumps(controlled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, cache in caches.items():
        (CACHE_DIR / f"calibration_{name}.json").write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    keys = {
        "protocol": PROTOCOL,
        "calibration_ids": [row["id"] for row in rows],
        "hop_by_item": [supporting_count(row) for row in rows],
        "retrievers": {
            name: {
                "representation_auc": float(np.mean(values["auc"])),
                "representation_margin": float(np.mean(values["auc"]) - 0.5),
                "count_state_by_item": values["count_state"],
                "topology_state_by_item": values["topology_state"],
            }
            for name, values in diagnostics.items()
        },
        "final_annotations_used": False,
    }
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    KEYS.write_text(json.dumps(keys, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["retrievers"] = list(RETRIEVERS)
    manifest["calibration_candidate_count_distribution"] = dict(Counter(len(row["paragraphs"]) for row in rows))
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": manifest, "keys": keys}, ensure_ascii=False, indent=2))


def build_final(rows: list[dict], device: str, embedding_model: str) -> None:
    if not DECISIONS.exists():
        raise RuntimeError("V4 decisions must be frozen before final cache construction")
    documents_by_item, embeddings, queries = encode(rows, device, embedding_model)
    caches = {name: {} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        documents = documents_by_item[row_index]
        bge = embeddings[row_index] @ queries[row_index]
        bm25 = bm25_scores(row["question"], documents)
        tfidf = tfidf_scores(row["question"], documents)
        scores_by_name = {"bge": bge, "bm25": bm25, "tfidf": tfidf, "rrf": rrf_scores(order(bge), order(bm25))}
        for name, scores in scores_by_name.items():
            caches[name][row["id"]] = {
                "actual": [passage(row, documents, scores, position) for position in order(scores)[:K]]
            }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, cache in caches.items():
        (CACHE_DIR / f"final_{name}.json").write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = {
        "protocol": PROTOCOL,
        "num_final": len(rows),
        "decisions_frozen_before_cache": True,
        "final_supporting_roles_accessed_during_ranking": False,
        "fixed_top_k": K,
    }
    path = ROOT / "outputs/diagnostics/argusqa_musique_v4_final_build_audit.json"
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["calibration", "final"], required=True)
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
    parser.add_argument("--prior-manifest", type=Path, default=OLD_MANIFEST)
    parser.add_argument("--v3-manifest", type=Path, default=V3_MANIFEST)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    raw = read_source(args.source)
    if args.stage == "calibration":
        calibration, _, manifest = freeze_selection(
            raw,
            args.source,
            args.archive,
            args.prior_manifest,
            args.v3_manifest,
        )
        build_calibration(calibration, args.device, args.embedding_model, manifest)
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        by_id = {row["id"]: row for row in raw}
        build_final(
            [by_id[item_id] for item_id in manifest["final_ids"]],
            args.device,
            args.embedding_model,
        )


if __name__ == "__main__":
    main()
