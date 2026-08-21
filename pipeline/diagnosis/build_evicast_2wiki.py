"""Build the frozen EviCast 2WikiMultiHopQA prospective experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.diagnosis.build_argusqa_hotpotqa import allocate, paragraph_text, source_sha256
from pipeline.diagnosis.build_argusqa_musique import bm25_scores, order, pairwise_auc, rrf_scores, tfidf_scores
from pipeline.public_io import public_path_label


CAL_DATA = ROOT / "data/evicast_2wiki_calibration.json"
FINAL_DATA = ROOT / "data/evicast_2wiki_final.json"
MANIFEST = ROOT / "data/evicast_2wiki_manifest.json"
CACHE_DIR = ROOT / "cache/retrieval/evicast_2wiki"
KEYS = ROOT / "outputs/diagnostics/evicast_2wiki_keys.json"
DECISIONS = ROOT / "outputs/diagnostics/evicast_2wiki_decisions.json"
PROTOCOL = "EviCast 2WikiMultiHopQA Prospective Protocol"
RETRIEVERS = ("bge", "bm25", "tfidf", "rrf")
SEED = 20260824
CAL_SIZE = 128
FINAL_SIZE = 512
K = 2


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text)).lower()
    return " ".join("".join(character if character.isalnum() else " " for character in value).split())


def stable_key(item_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{item_id}".encode()).hexdigest()


def parse_source(source: Path) -> list[dict]:
    parsed = []
    for source_row in pq.read_table(source).to_pylist():
        context = json.loads(source_row["context"])
        supporting = json.loads(source_row["supporting_facts"])
        parsed.append({
            "id": source_row["_id"],
            "type": source_row["type"],
            "question": source_row["question"],
            "answer": source_row["answer"],
            "context": {
                "title": [item[0] for item in context],
                "sentences": [item[1] for item in context],
            },
            "supporting_facts": {
                "title": [item[0] for item in supporting],
                "sent_id": [item[1] for item in supporting],
            },
            "evidences": json.loads(source_row["evidences"]),
        })
    return parsed


def texts(row: dict) -> list[str]:
    return [
        paragraph_text(title, sentences)
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])
    ]


def role_positions(row: dict) -> tuple[int, int] | None:
    if row["type"] not in {"compositional", "inference"}:
        return None
    titles = list(row["context"]["title"])
    gold_titles = set(row["supporting_facts"]["title"])
    if len(titles) != 10 or len(set(titles)) != 10 or len(gold_titles) != K or not gold_titles <= set(titles):
        return None
    answer = normalize(row["answer"])
    if not answer:
        return None
    support_positions = [index for index, title in enumerate(titles) if title in gold_titles]
    documents = texts(row)
    matches = [index for index in support_positions if answer in normalize(documents[index])]
    if len(matches) != 1:
        return None
    terminal = matches[0]
    bridge = next(index for index in support_positions if index != terminal)
    return terminal, bridge


def record(row: dict) -> dict:
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
    }


def freeze_selection(raw: list[dict], source: Path) -> tuple[list[dict], list[dict], dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in raw:
        if role_positions(row) is not None:
            groups[row["type"]].append(row)
    if {name: len(rows) for name, rows in groups.items()} != {"compositional": 5071, "inference": 1533}:
        raise RuntimeError("2Wiki aggregate eligibility changed from the frozen audit")
    for rows in groups.values():
        rows.sort(key=lambda row: stable_key(row["id"]))
    cal_quota = allocate(groups, CAL_SIZE)
    calibration, remaining = [], {}
    for name, rows in groups.items():
        calibration.extend(rows[: cal_quota[name]])
        remaining[name] = rows[cal_quota[name] :]
    final_quota = allocate(remaining, FINAL_SIZE)
    final = [row for name, rows in remaining.items() for row in rows[: final_quota[name]]]
    calibration.sort(key=lambda row: stable_key(row["id"]))
    final.sort(key=lambda row: stable_key(row["id"]))
    cal_ids = {row["id"] for row in calibration}
    final_ids = {row["id"] for row in final}
    if len(calibration) != CAL_SIZE or len(final) != FINAL_SIZE or cal_ids & final_ids:
        raise RuntimeError("Frozen 2Wiki split is invalid")
    CAL_DATA.write_text(json.dumps([record(row) for row in calibration], ensure_ascii=False, indent=2) + "\n")
    FINAL_DATA.write_text(json.dumps([record(row) for row in final], ensure_ascii=False, indent=2) + "\n")
    manifest = {
        "protocol": PROTOCOL,
        "frozen_protocol": "EVICAST_2WIKI_PROTOCOL.md",
        "development_disclosure": (
            "specified after StrategyQA proof-topology results; only source schema, "
            "aggregate type counts, and aggregate role eligibility were audited"
        ),
        "seed": SEED,
        "source": public_path_label(source),
        "source_sha256": source_sha256(source),
        "source_license": "Apache-2.0",
        "eligible_rows": sum(len(rows) for rows in groups.values()),
        "eligible_by_type": {name: len(rows) for name, rows in sorted(groups.items())},
        "calibration_ids": [row["id"] for row in calibration],
        "final_ids": [row["id"] for row in final],
        "calibration_size": len(calibration),
        "final_size": len(final),
        "stratum_quotas": {"calibration": cal_quota, "final": final_quota},
        "all_overlaps": 0,
        "fixed_top_k": K,
        "role_rule": "normalized answer occurs in exactly one supporting title-plus-paragraph",
        "retrieval_rankings_seen_before_protocol": False,
        "generator_outputs_seen_before_protocol": False,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return calibration, final, manifest


def encode(
    rows: list[dict], device: str, embedding_model: str
) -> tuple[list[list[str]], list[np.ndarray], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(embedding_model, device=device)
    documents = [texts(row) for row in rows]
    queries = encoder.encode(
        [row["question"] for row in rows], batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    ).astype(np.float32)
    flat = encoder.encode(
        [text for item in documents for text in item], batch_size=16,
        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True,
    ).astype(np.float32)
    embeddings, offset = [], 0
    for item in documents:
        embeddings.append(flat[offset : offset + len(item)])
        offset += len(item)
    if offset != len(flat):
        raise RuntimeError("2Wiki embedding offsets are not aligned")
    return documents, embeddings, queries


def passage(row: dict, documents: list[str], scores: np.ndarray, position: int) -> dict:
    return {
        "title": row["context"]["title"][position],
        "text": documents[position],
        "similarity": float(scores[position]),
    }


def topology(selected: list[int], terminal: int, bridge: int) -> str:
    if terminal not in selected:
        return "N"
    return "AB" if bridge in selected else "A"


def build_calibration(
    rows: list[dict], device: str, embedding_model: str, manifest: dict
) -> None:
    documents_by_item, embeddings, queries = encode(rows, device, embedding_model)
    caches = {name: {} for name in RETRIEVERS}
    controlled = {}
    diagnostics = {name: {"auc": [], "count_state": [], "topology_state": []} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        documents = documents_by_item[row_index]
        bge = embeddings[row_index] @ queries[row_index]
        bm25 = bm25_scores(row["question"], documents)
        tfidf = tfidf_scores(row["question"], documents)
        scores_by_name = {
            "bge": bge,
            "bm25": bm25,
            "tfidf": tfidf,
            "rrf": rrf_scores(order(bge), order(bm25)),
        }
        roles = role_positions(row)
        if roles is None:
            raise RuntimeError(f"Selected item lost role eligibility: {row['id']}")
        terminal, bridge = roles
        support_positions = {terminal, bridge}
        bge_order = order(bge)
        distractors = [index for index in bge_order if index not in support_positions]
        support_ranked = [index for index in bge_order if index in support_positions]
        arms = {
            "misleading": distractors[:K],
            "partial": [support_ranked[0], distractors[0]],
            "supportive": support_ranked,
            "no_answer": [bridge, distractors[0]],
            "answer_only": [terminal, distractors[0]],
            "answer_bridge": [terminal, bridge],
        }
        for arm, selected in arms.items():
            if len(set(selected)) != K:
                raise RuntimeError(f"Invalid {arm} intervention for {row['id']}")
            arms[arm] = sorted(selected, key=lambda index: (-float(bge[index]), index))
        controlled[row["id"]] = {
            arm: [passage(row, documents, bge, position) for position in selected]
            for arm, selected in arms.items()
        }
        for name, scores in scores_by_name.items():
            selected = order(scores)[:K]
            caches[name][row["id"]] = {
                "actual": [passage(row, documents, scores, position) for position in selected]
            }
            diagnostics[name]["auc"].append(pairwise_auc(scores, support_positions))
            diagnostics[name]["count_state"].append(sum(position in support_positions for position in selected))
            diagnostics[name]["topology_state"].append(topology(selected, terminal, bridge))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "calibration_shared.json").write_text(json.dumps(controlled, ensure_ascii=False, indent=2) + "\n")
    for name, cache in caches.items():
        (CACHE_DIR / f"calibration_{name}.json").write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n")
    keys = {
        "protocol": PROTOCOL,
        "calibration_ids": [row["id"] for row in rows],
        "stratum_by_item": [row["type"] for row in rows],
        "retrievers": {
            name: {
                "representation_auc": float(np.mean(values["auc"])),
                "representation_margin": float(np.mean(values["auc"]) - 0.5),
                "count_state_by_item": values["count_state"],
                "topology_state_by_item": values["topology_state"],
            }
            for name, values in diagnostics.items()
        },
        "final_outputs_rankings_or_outcomes_used": False,
    }
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    KEYS.write_text(json.dumps(keys, ensure_ascii=False, indent=2) + "\n")
    manifest["retrievers"] = list(RETRIEVERS)
    manifest["calibration_distribution"] = dict(Counter(keys["stratum_by_item"]))
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"manifest": manifest, "keys": keys}, ensure_ascii=False, indent=2))


def build_final(rows: list[dict], device: str, embedding_model: str) -> None:
    if not DECISIONS.exists():
        raise RuntimeError("2Wiki decisions must be frozen before final cache construction")
    documents_by_item, embeddings, queries = encode(rows, device, embedding_model)
    caches = {name: {} for name in RETRIEVERS}
    for row_index, row in enumerate(rows):
        documents = documents_by_item[row_index]
        bge = embeddings[row_index] @ queries[row_index]
        bm25 = bm25_scores(row["question"], documents)
        tfidf = tfidf_scores(row["question"], documents)
        scores_by_name = {
            "bge": bge,
            "bm25": bm25,
            "tfidf": tfidf,
            "rrf": rrf_scores(order(bge), order(bm25)),
        }
        for name, scores in scores_by_name.items():
            caches[name][row["id"]] = {
                "actual": [passage(row, documents, scores, position) for position in order(scores)[:K]]
            }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, cache in caches.items():
        (CACHE_DIR / f"final_{name}.json").write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n")
    audit = {
        "protocol": PROTOCOL,
        "num_final": len(rows),
        "decisions_frozen_before_cache": True,
        "final_answers_supports_or_roles_accessed_during_ranking": False,
        "fixed_top_k": K,
    }
    path = ROOT / "outputs/diagnostics/evicast_2wiki_final_build_audit.json"
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibration", "final"), required=True)
    parser.add_argument("--source", type=Path, required=True, help="2WikiMultiHopQA Parquet file")
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="SentenceTransformer path or Hugging Face model identifier",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    raw = parse_source(args.source)
    if args.stage == "calibration":
        calibration, _, manifest = freeze_selection(raw, args.source)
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
