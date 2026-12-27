"""Build the document sets and the question splits from SQuAD 1.1.

Usage: python -m evaluation.build_dataset path/to/dev-v1.1.json path/to/train-v1.1.json

- dev and heldout come from different articles of the SQuAD development file. All
  of its articles form the first document set, data/corpus.jsonl.
- test comes from articles of the SQuAD training file that the claim checker is
  never trained on. Its document set, data/corpus_test.jsonl, holds those
  articles as well as the first set.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from aegis.config import ROOT

SEED = 13
DEV_ARTICLES, HELDOUT_ARTICLES, TEST_ARTICLES = 12, 36, 36
PER_ARTICLE = 5
MAX_GOLD_WORDS = 4  # Longer reference answers cannot be graded fairly by text matching.
VAGUE = re.compile(r"\b(this|these|that|those|he|she|they|it|his|her|their|its|him|them)\b", re.I)


def stands_alone(question: str) -> bool:
    """Keep questions that name something specific and do not lean on an unseen paragraph."""
    names = re.findall(r"(?<!^)\b[A-Z][a-z]{2,}", question)
    return bool(names) and not VAGUE.search(question) and len(question.split()) >= 6


def gradable(gold: list[str]) -> bool:
    return all(len(g.split()) <= MAX_GOLD_WORDS for g in gold)


def test_articles(train: list[dict]) -> set[str]:
    """Titles set aside for testing, chosen before any training."""
    titles = sorted(a["title"] for a in train)
    return set(random.Random(SEED).sample(titles, min(TEST_ARTICLES, len(titles))))


def collect(squad: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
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
    return corpus, questions


def pick(questions: dict[str, list[dict]], titles: list[str], rng: random.Random) -> list[dict]:
    picked = [rng.sample(questions[t], min(PER_ARTICLE, len(questions[t]))) for t in titles]
    # One question per article in turn, so the first N questions always cover many articles.
    return [qs[i] for i in range(PER_ARTICLE) for qs in picked if i < len(qs)]


def build(squad: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    corpus, questions = collect(squad)
    rng = random.Random(SEED)
    titles = sorted(questions)
    rng.shuffle(titles)
    parts = {
        "dev": titles[:DEV_ARTICLES],
        "heldout": titles[DEV_ARTICLES : DEV_ARTICLES + HELDOUT_ARTICLES],
    }
    return corpus, {name: pick(questions, chosen, rng) for name, chosen in parts.items()}


def build_test(train: list[dict]) -> tuple[list[dict], list[dict]]:
    held = test_articles(train)
    corpus, questions = collect([a for a in train if a["title"] in held])
    return corpus, pick(questions, sorted(questions), random.Random(SEED))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    dev_file, train_file = (json.loads(Path(p).read_text(encoding="utf-8"))["data"] for p in sys.argv[1:3])
    corpus, splits = build(dev_file)
    test_corpus, splits["test"] = build_test(train_file)
    write_jsonl(ROOT / "data" / "corpus.jsonl", corpus)
    write_jsonl(ROOT / "data" / "corpus_test.jsonl", corpus + test_corpus)
    for name, rows in splits.items():
        write_jsonl(ROOT / "data" / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} questions from {len({r['article'] for r in rows})} articles")
    print(f"corpus: {len(corpus)} passages, with test articles {len(corpus) + len(test_corpus)}")


if __name__ == "__main__":
    main()
