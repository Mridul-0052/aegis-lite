"""Compare answers before and after verification.

Usage: python -m evaluation.run --split dev|heldout|test --name my-run [--limit 40] [--answers-from other-run]
       [--check grounded]

Each question gives three answers: the model alone, the same answer after
verification, and ordinary retrieval-augmented answering. Rows are appended as
they finish, so an interrupted run continues where it stopped. With
--check grounded, the retrieval-augmented answer is verified instead of the
model's own. More of those are right, so it is the better test for false corrections.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from aegis.config import ROOT, Settings
from aegis.llm import LLMError
from aegis.pipeline import Aegis
from aegis.schemas import Usage

from .metrics import summarise


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def timed(call, *args):
    start = time.perf_counter()
    result = call(*args)
    return result, time.perf_counter() - start


def baseline_answers(aegis: Aegis, question: str) -> dict:
    (original, answer_usage), answer_seconds = timed(aegis.answer, question)
    (grounded, grounded_usage), grounded_seconds = timed(aegis.grounded_answer, question)
    return {
        "original": original,
        "answer_usage": answer_usage.model_dump(),
        "answer_seconds": answer_seconds,
        "grounded": grounded,
        "grounded_usage": grounded_usage.model_dump(),
        "grounded_seconds": grounded_seconds,
        "retrieved": [p.id for p in aegis.retriever.search(question, aegis.top_k)],
    }


def verified(aegis: Aegis, question: str, original: str) -> dict:
    start = time.perf_counter()
    try:
        result = aegis.verify(question, original)
    except LLMError as error:
        # A failed check leaves the answer as it was, and is counted in the report.
        return {
            "final": original,
            "claims": [],
            "edits": [],
            "rejected_edits": [],
            "verify_usage": Usage().model_dump(),
            "verify_seconds": time.perf_counter() - start,
            "stage_seconds": {},
            "error": str(error),
        }
    return {
        "final": result.final_answer,
        "claims": [c.model_dump(mode="json", exclude={"passages"}) for c in result.claims],
        "edits": [e.model_dump() for e in result.edits],
        "rejected_edits": [e.model_dump() for e in result.rejected_edits],
        "verify_usage": result.usage.model_dump(),
        "verify_seconds": time.perf_counter() - start,
        "stage_seconds": result.seconds,
        "error": None,
    }


def report(name: str, config: dict, metrics: dict) -> str:
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    settings = config["settings"]
    before = {"alone": "model alone", "grounded": "retrieval-augmented"}[config["check"]]
    low, high = metrics["accuracy_change_ci95"]
    words = metrics["answer_words_mean"]
    model = settings[{"anthropic": "model", "local": "local_model", "openvino": "openvino_model"}[settings["provider"]]]
    checker = settings["labeler"]
    if checker == "nli":
        checker += ", trained" if settings.get("checker_weights") else ", as published"
    return f"""# {name}

Split: {config['split']}. Questions: {metrics['questions']}. Model: {model}. Labeler: {checker}.

| Measure | Value |
|---|---|
| Accuracy before verification ({before}) | {pct(metrics['accuracy_before'])} |
| Accuracy, after verification | {pct(metrics['accuracy_after'])} |
| Change (95% interval) | {metrics['accuracy_change'] * 100:+.1f} points ({low * 100:+.1f} to {high * 100:+.1f}) |
| McNemar p | {metrics['mcnemar_p']:.3g} |
| Accuracy, retrieval-augmented without verification | {pct(metrics['accuracy_grounded'])} |
| Wrong answers fixed | {metrics['wrong_answers_fixed']} ({pct(metrics['fix_rate'])} of wrong answers) |
| Right answers broken | {metrics['right_answers_broken']} (false correction rate {pct(metrics['false_correction_rate'])}) |
| Answers changed | {metrics['answers_changed']}, of which right afterwards: {pct(metrics['changed_answers_right'])} |
| Wrong answers flagged | {pct(metrics['flag_recall'])} |
| Right answers flagged | {pct(metrics['false_flag_rate'])} |
| Source passage retrieved | {pct(metrics['retrieval_hit_rate'])} |
| Verifications that failed | {metrics['failed_verifications']} |
| Median seconds: answer / verification / retrieval-augmented | {metrics['answer_seconds_median']:.2f} / {metrics['verify_seconds_median']:.2f} / {metrics['grounded_seconds_median']:.2f} |
| Mean API cost: answer / verification / retrieval-augmented | ${metrics['answer_cost_mean_usd']:.5f} / ${metrics['verify_cost_mean_usd']:.5f} / ${metrics['grounded_cost_mean_usd']:.5f} |
| Mean words: original / verified / retrieval-augmented | {words['original']:.1f} / {words['final']:.1f} / {words['grounded']:.1f} |
| Mean tokens: answer / verification | {metrics['answer_tokens_mean']:.0f} / {metrics['verify_tokens_mean']:.0f} |
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "heldout", "test"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--answers-from", help="Reuse the unverified answers of another run, to compare settings fairly")
    parser.add_argument("--check", choices=["alone", "grounded"], default="alone", help="Which answer to verify")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.split == "test":  # Those articles have their own document set.
        settings = replace(settings, corpus=str(ROOT / "data" / "corpus_test.jsonl"))
    folder = ROOT / "results" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    config = {"split": args.split, "check": args.check, "settings": asdict(settings) | {"corpus": Path(settings.corpus).name, "checker_weights": Path(settings.checker_weights).name}}
    config_file = folder / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise SystemExit(f"{folder} holds a run with other settings. Choose another --name.")
    config_file.write_text(json.dumps(config, indent=2) + "\n")

    questions = read_jsonl(ROOT / "data" / f"{args.split}.jsonl")[: args.limit]
    rows_file = folder / "rows.jsonl"
    done = {r["id"] for r in read_jsonl(rows_file)}
    reuse = {}
    if args.answers_from:
        kept = ("original", "answer_usage", "answer_seconds", "grounded", "grounded_usage", "grounded_seconds", "retrieved")
        reuse = {r["id"]: {k: r[k] for k in kept} for r in read_jsonl(ROOT / "results" / args.answers_from / "rows.jsonl")}

    todo = [q for q in questions if q["id"] not in done]
    if todo:
        aegis = Aegis.from_settings(settings)
        with rows_file.open("a", encoding="utf-8") as out:
            for i, q in enumerate(todo, 1):
                answers = reuse.get(q["id"]) or baseline_answers(aegis, q["question"])
                if args.check == "grounded":
                    answers = answers | {
                        "original": answers["grounded"],
                        "answer_usage": answers["grounded_usage"],
                        "answer_seconds": answers["grounded_seconds"],
                    }
                row = q | answers | verified(aegis, q["question"], answers["original"])
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{i}/{len(todo)}", flush=True)

    wanted = {q["id"] for q in questions}
    metrics = summarise([r for r in read_jsonl(rows_file) if r["id"] in wanted])
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    text = report(args.name, config, metrics)
    (folder / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
