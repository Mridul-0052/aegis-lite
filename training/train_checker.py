"""Fine-tune the claim checker on pairs from training.build_pairs.

Usage: python -m training.train_checker pairs.jsonl models/checker [--limit N]

Runs on a CPU. One pair in twenty is kept back to report accuracy. Only the
differences from the published model are saved (see aegis/weights.py).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from aegis.weights import save_changes

BASE = "cross-encoder/nli-deberta-v3-small"
BATCH, MAX_TOKENS, RATE, LOG = 16, 160, 3e-5, 25


def batches(rows: list[dict], shuffle: random.Random | None = None) -> list[list[dict]]:
    """Batches of similar length, which wastes less time on padding."""
    if shuffle:
        shuffle.shuffle(rows)
    pools = [sorted(rows[i : i + BATCH * 50], key=lambda r: len(r["premise"]) + len(r["hypothesis"])) for i in range(0, len(rows), BATCH * 50)]
    out = [pool[i : i + BATCH] for pool in pools for i in range(0, len(pool), BATCH)]
    if shuffle:
        shuffle.shuffle(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs")
    parser.add_argument("out")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=torch.float32)
    # The word embeddings are two thirds of the weights. Leaving them as they are
    # makes a step several times faster on a CPU.
    model.base_model.embeddings.requires_grad_(False)
    ids = {label.lower(): i for i, label in model.config.id2label.items()}

    rows = [json.loads(line) for line in Path(args.pairs).open(encoding="utf-8")][: args.limit]
    held, rows = rows[: len(rows) // 20], rows[len(rows) // 20 :]

    def encode(batch: list[dict]):
        inputs = tokenizer([r["premise"] for r in batch], [r["hypothesis"] for r in batch], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        return inputs, torch.tensor([ids[r["label"]] for r in batch])

    def report() -> None:
        model.eval()
        right = dict.fromkeys(ids, 0)
        with torch.inference_mode():
            for batch in batches(held):
                inputs, labels = encode(batch)
                for row, hit in zip(batch, (model(**inputs).logits.argmax(-1) == labels).tolist()):
                    right[row["label"]] += int(hit)
        print("kept-back accuracy:", {k: round(v / max(1, sum(r["label"] == k for r in held)), 3) for k, v in right.items()}, flush=True)

    report()
    plan = batches(rows, random.Random(0))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, len(plan) // 10, len(plan))
    model.train()
    start, total = time.time(), 0.0
    for step, batch in enumerate(plan, 1):
        inputs, labels = encode(batch)
        with torch.autocast("cpu", torch.bfloat16):  # about twice as fast on recent CPUs
            logits = model(**inputs).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        total += loss.item()
        if step % LOG == 0:
            print(f"step {step}/{len(plan)} loss {total / LOG:.3f} {(time.time() - start) / step:.2f} s/step", flush=True)
            total = 0.0
    report()
    trained = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    published = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=torch.float32).state_dict()
    save_changes(published, trained, Path(args.out))


if __name__ == "__main__":
    main()
