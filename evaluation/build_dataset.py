"""Build the document set and the question splits from the SQuAD 1.1 development file.

Usage: python -m evaluation.build_dataset path/to/dev-v1.1.json

Development and held-out questions come from different articles. All articles go
into the one document set, as they would in a real deployment.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from aegis.config import ROOT

SEED = 13
DEV_ARTICLES, HELDOUT_ARTICLES = 12, 36
PER_ARTICLE = 5
MAX_GOLD_WORDS = 4  # Longer reference answers cannot be graded fairly by text matching.
VAGUE = re.compile(r"\b(this|these|that|those|he|she|they|it|his|her|their|its|him|them)\b", re.I)


def stands_alone(question: str) -> bool:
    """Keep questions that name something specific and do not lean on an unseen paragraph."""
    names = re.findall(r"(?<!^)\b[A-Z][a-z]{2,}", question)
    return bool(names) and not VAGUE.search(question) and len(question.split()) >= 6


def gradable(gold: list[str]) -> bool:
    return all(len(g.split()) <= MAX_GOLD_WORDS for g in gold)


def build(squad: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    corpus, questions = [], {}
    for article in squad:
        title = article["title"].replace("_", " ")
        questions[title] = []
        for i, paragraph in enumerate(article["paragraphs"]):
            passage_id = f"{article['title']}#{i}"
            corpus.append({"id": passage_id, "title": title, "text": paragraph["context"].strip()})
            for qa in paragraph["qas"]:
                gold = sorted({a["text"] for a in qa["answers"]})
                if stands_alone(qa["question"]) and gradable(gold):
                    questions[title].append(
                        {
                            "id": qa["id"],
                            "question": qa["question"].strip(),
                            "gold": gold,
                            "gold_passage": passage_id,
                            "article": title,
                        }
                    )

    rng = random.Random(SEED)
    titles = sorted(questions)
    rng.shuffle(titles)
    parts = {
        "dev": titles[:DEV_ARTICLES],
        "heldout": titles[DEV_ARTICLES : DEV_ARTICLES + HELDOUT_ARTICLES],
    }
    splits = {}
    for name, chosen in parts.items():
        picked = [rng.sample(questions[t], min(PER_ARTICLE, len(questions[t]))) for t in chosen]
        # One question per article in turn, so the first N questions always cover many articles.
        splits[name] = [qs[i] for i in range(PER_ARTICLE) for qs in picked if i < len(qs)]
    return corpus, splits


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    squad = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["data"]
    corpus, splits = build(squad)
    write_jsonl(ROOT / "data" / "corpus.jsonl", corpus)
    for name, rows in splits.items():
        write_jsonl(ROOT / "data" / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} questions from {len({r['article'] for r in rows})} articles")
    print(f"corpus: {len(corpus)} passages")


if __name__ == "__main__":
    main()
