"""Scoring. No model is involved, so the verifier never grades itself."""

from __future__ import annotations

import math
import random
import re
import string
import unicodedata
from statistics import median


NUMBERS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = "".join(" " if c in string.punctuation + "–—’‘“”" else c for c in text)
    return " ".join(NUMBERS.get(w, w) for w in text.split() if w not in {"a", "an", "the"})


def is_correct(answer: str, gold: list[str]) -> bool:
    """True when the answer contains any accepted gold answer as whole words."""
    padded = f" {normalise(answer)} "
    return any(normalise(g) and f" {normalise(g)} " in padded for g in gold)


def mcnemar_p(fixed: int, broken: int) -> float:
    """Exact two-sided McNemar test on the answers whose correctness changed."""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_ci(differences: list[int], samples: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval for a mean paired difference."""
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarise(rows: list[dict]) -> dict:
    """Aggregate per-question records from evaluation.run."""
    if not rows:
        raise ValueError("No results to summarise")
    n = len(rows)
    before = [is_correct(r["original"], r["gold"]) for r in rows]
    after = [is_correct(r["final"], r["gold"]) for r in rows]
    grounded = [is_correct(r["grounded"], r["gold"]) for r in rows]
    fixed = sum(a and not b for b, a in zip(before, after))
    broken = sum(b and not a for b, a in zip(before, after))
    low, high = bootstrap_ci([a - b for b, a in zip(before, after)])
    flagged = [any(c["label"] != "supported" for c in r["claims"]) for r in rows]
    changed = [ok for ok, r in zip(after, rows) if r["original"] != r["final"]]
    labels = [c["label"] for r in rows for c in r["claims"]]
    verify_seconds = [r["verify_seconds"] for r in rows]

    return {
        "questions": n,
        "accuracy_before": sum(before) / n,
        "accuracy_after": sum(after) / n,
        "accuracy_change": (sum(after) - sum(before)) / n,
        "accuracy_change_ci95": [low, high],
        "mcnemar_p": mcnemar_p(fixed, broken),
        "accuracy_grounded": sum(grounded) / n,
        "wrong_answers_fixed": fixed,
        "right_answers_broken": broken,
        "fix_rate": ratio(fixed, n - sum(before)),
        "false_correction_rate": ratio(broken, sum(before)),
        "right_answers_edited": sum(b and r["original"] != r["final"] for b, r in zip(before, rows)),
        "answers_changed": len(changed),
        "changed_answers_right": ratio(sum(changed), len(changed)),
        "flag_recall": ratio(sum(f and not b for f, b in zip(flagged, before)), n - sum(before)),
        "flag_precision": ratio(sum(f and not b for f, b in zip(flagged, before)), sum(flagged)),
        "false_flag_rate": ratio(sum(f and b for f, b in zip(flagged, before)), sum(before)),
        "claims": {label: labels.count(label) for label in ("supported", "contradicted", "insufficient_evidence")},
        # Longer answers have more chances to contain a gold answer by luck, so length is reported too.
        "answer_words_mean": {k: sum(len(r[k].split()) for r in rows) / n for k in ("original", "final", "grounded")},
        "failed_verifications": sum(r["error"] is not None for r in rows),
        "retrieval_hit_rate": sum(r["gold_passage"] in r["retrieved"] for r in rows) / n,
        "answer_seconds_median": median(r["answer_seconds"] for r in rows),
        "verify_seconds_median": median(verify_seconds),
        "verify_seconds_p95": percentile(verify_seconds, 0.95),
        "grounded_seconds_median": median(r["grounded_seconds"] for r in rows),
        "answer_cost_mean_usd": sum(r["answer_usage"]["cost_usd"] for r in rows) / n,
        "verify_cost_mean_usd": sum(r["verify_usage"]["cost_usd"] for r in rows) / n,
        "grounded_cost_mean_usd": sum(r["grounded_usage"]["cost_usd"] for r in rows) / n,
        "answer_tokens_mean": sum(r["answer_usage"]["input_tokens"] + r["answer_usage"]["output_tokens"] for r in rows) / n,
        "verify_tokens_mean": sum(r["verify_usage"]["input_tokens"] + r["verify_usage"]["output_tokens"] for r in rows) / n,
    }
