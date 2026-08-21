"""Run resumable text-only EviCast arms with Phi-4-multimodal-instruct."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.public_io import public_path_label
from pipeline.inference.run_argusqa_hotpotqa import (
    SYSTEM,
    f1_score,
    first_answer_line,
    normalize_answer,
    prompt,
)


USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|end|>"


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
        help="Path or Hugging Face identifier of a Phi-4 multimodal checkpoint.",
    )
    parser.add_argument(
        "--model-label",
        help="Public model label stored in output metadata instead of a local path.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--attention-implementation",
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
    )
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--retrieval-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-name", required=True)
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

    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype="auto",
        _attn_implementation=args.attention_implementation,
    ).to(args.device).eval()
    generation_config = GenerationConfig.from_pretrained(args.model, "generation_config.json")
    original_forward = model.forward

    def patched_forward(*forward_args, **kwargs):
        if kwargs.get("num_logits_to_keep") is None:
            logits_to_keep = kwargs.pop("logits_to_keep", None)
            kwargs["num_logits_to_keep"] = logits_to_keep if isinstance(logits_to_keep, int) else 0
        return original_forward(*forward_args, **kwargs)

    model.forward = patched_forward
    completed = list(existing.values())
    for start in tqdm(range(0, len(pending), args.batch_size), desc=f"phi4/{args.split}/{args.arm}"):
        batch = pending[start : start + args.batch_size]
        texts, used_documents = [], []
        for item in batch:
            documents = [] if args.arm == "base" else retrieval[item["id"]][args.arm]
            used_documents.append(documents)
            body = f"{SYSTEM}\n\n{prompt(item, documents)}"
            texts.append(f"{USER}{body}{END}{ASSISTANT}")
        inputs = processor(text=texts, images=None, padding=True, return_tensors="pt").to(args.device)
        prompt_tokens = inputs["attention_mask"].sum(dim=1).tolist()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                generation_config=generation_config,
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
            item_order = {item["id"]: index for index, item in enumerate(items)}
            completed.sort(key=lambda row: item_order[row["id"]])
            save(args.output, args, completed)
    if not pending:
        save(args.output, args, completed)


if __name__ == "__main__":
    main()
