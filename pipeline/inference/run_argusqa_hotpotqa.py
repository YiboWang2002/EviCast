"""Run one resumable multihop-QA arm for the frozen EviCast protocol."""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.public_io import public_path_label

SYSTEM = (
    "Answer the question using the supplied evidence when present. "
    "Return only the concise answer, without explanation or formatting."
)


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def remove_punctuation(value: str) -> str:
        return "".join(character for character in value if character not in string.punctuation)

    return " ".join(remove_articles(remove_punctuation(text.lower())).split())


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    if normalized_prediction in {"yes", "no", "noanswer"} and normalized_prediction != normalized_ground_truth:
        return 0.0, 0.0, 0.0
    if normalized_ground_truth in {"yes", "no", "noanswer"} and normalized_prediction != normalized_ground_truth:
        return 0.0, 0.0, 0.0
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    overlap = sum(common.values())
    if not prediction_tokens or not ground_truth_tokens or overlap == 0:
        return 0.0, 0.0, 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall), precision, recall


def prompt(item: dict, documents: list[dict]) -> str:
    evidence = ""
    if documents:
        blocks = [f"[{index}] {document['text']}" for index, document in enumerate(documents, 1)]
        evidence = "Evidence:\n" + "\n\n".join(blocks) + "\n\n"
    return f"{evidence}Question: {item['question']}\nAnswer:"


def first_answer_line(raw: str) -> str:
    """Apply the execution-time parsing rule frozen before formal inference."""
    for line in raw.splitlines():
        value = line.strip()
        if value:
            return re.sub(r"^answer\s*:\s*", "", value, flags=re.IGNORECASE).strip()
    return ""


def load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"]: row for row in payload.get("samples", [])}


def save(path: Path, args: argparse.Namespace, rows: list[dict]) -> None:
    payload = {
        "protocol": args.protocol_name,
        "split": args.split,
        "arm": args.arm,
        "model": args.model_label or public_path_label(args.model),
        "max_new_tokens": args.max_new_tokens,
        "num_samples": len(rows),
        "metrics": {
            "f1": sum(row["f1"] for row in rows) / len(rows) if rows else 0.0,
            "exact_match": sum(row["exact_match"] for row in rows) / len(rows) if rows else 0.0,
        },
        "samples": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    import torch
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["calibration", "final"], required=True)
    parser.add_argument(
        "--arm",
        choices=[
            "base", "supportive", "partial", "misleading",
            "no_answer", "answer_only", "answer_bridge", "actual",
        ],
        required=True,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path or Hugging Face identifier of a Qwen2.5-Omni checkpoint.",
    )
    parser.add_argument(
        "--model-label",
        help="Public model label stored in output metadata instead of a local path.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device map, such as auto, cuda:0, or cpu.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Frozen evaluation dataset JSON",
    )
    parser.add_argument(
        "--protocol-name",
        default="EviCast Open-Ended Retrieval Diagnosis v1.0",
        help="Protocol label recorded in the output artifact.",
    )
    parser.add_argument(
        "--retrieval-cache",
        type=Path,
        required=True,
        help="Retrieval or controlled-evidence cache JSON",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.split == "final" and args.arm not in {"base", "actual"}:
        raise ValueError("Final evaluation only permits base and actual arms")

    items = json.loads(args.data_path.read_text(encoding="utf-8"))
    retrieval = json.loads(args.retrieval_cache.read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]
    existing = load_existing(args.output)
    pending = [item for item in items if item["id"] not in existing]

    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, torch_dtype="auto", device_map=args.device_map
    ).eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"

    completed = list(existing.values())
    for start in tqdm(range(0, len(pending), args.batch_size), desc=f"{args.split}/{args.arm}"):
        batch = pending[start : start + args.batch_size]
        texts, prompt_tokens, used_documents = [], [], []
        for item in batch:
            documents = [] if args.arm == "base" else retrieval[item["id"]][args.arm]
            used_documents.append(documents)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": prompt(item, documents)}]},
            ]
            texts.append(
                processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        inputs = processor(text=texts, return_tensors="pt", padding=True)
        inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
        prompt_tokens = inputs["attention_mask"].sum(dim=1).tolist()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
            )
        input_length = inputs["input_ids"].shape[1]
        answers = processor.batch_decode(
            output_ids[:, input_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        for item, documents, answer, token_count in zip(batch, used_documents, answers, prompt_tokens):
            raw_generation = answer.strip()
            prediction = first_answer_line(raw_generation)
            f1, precision, recall = f1_score(prediction, item["answer"])
            completed.append(
                {
                    **item,
                    "prediction": prediction,
                    "raw_generation": raw_generation,
                    "f1": f1,
                    "precision": precision,
                    "recall": recall,
                    "exact_match": float(normalize_answer(prediction) == normalize_answer(item["answer"])),
                    "prompt_tokens": int(token_count),
                    "retrieved_titles": [document["title"] for document in documents],
                }
            )
        if len(completed) % args.save_every == 0 or start + args.batch_size >= len(pending):
            order = {item["id"]: index for index, item in enumerate(items)}
            completed.sort(key=lambda row: order[row["id"]])
            save(args.output, args, completed)
    if not pending:
        save(args.output, args, completed)


if __name__ == "__main__":
    main()
