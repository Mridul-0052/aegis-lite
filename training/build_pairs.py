"""Build training pairs for the claim checker from the SQuAD 1.1 training file.

Usage: python -m training.build_pairs path/to/train-v1.1.json out.jsonl

Each pair is (premise, hypothesis, label). The premise is one or two sentences
of a passage. The hypothesis is a question followed by a statement, and the label
says whether the premise shows that the statement is a right answer to it:

entailment     the statement answers the question and the premise backs it
contradiction  the premise answers the question differently
neutral        the premise does not settle it, or the statement is true but
               does not answer the question

Articles used for testing are left out.
"""

from __future__ import annotations

import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

from aegis.labeling import with_question
from aegis.schemas import Passage
from aegis.text import split_sentences
from evaluation.build_dataset import test_articles
from evaluation.metrics import normalise

SEED = 7
QUESTIONS_PER_ARTICLE = 24


def kind(answer: str) -> str:
    """A rough answer type, so that wrong answers are believable."""
    if re.fullmatch(r"\D*\d{4}", answer):
        return "year"
    if re.search(r"\d", answer):
        return "number"
    return "name" if answer[:1].isupper() else "phrase"


def as_statement(question: str, answer: str) -> str | None:
    """Turn a simple question into a full sentence, such as "Who won?" into "Ann won."."""
    match = re.match(r"(?:who|what|which \w+|what \w+) ((?:is|was|were|are|has|had|did not|\w+ed|won|led|wrote|made) .+?)\??$", question, re.I)
    return f"{answer} {match.group(1)}." if match else None


padded = lru_cache(maxsize=None)(lambda text: f" {normalise(text)} ")


def contains(text: str, answer: str) -> bool:
    return padded(answer) in padded(text)


def article_pairs(article: dict, rng: random.Random) -> list[tuple[str, str, str]]:
    title = article["title"].replace("_", " ")
    paragraphs = [split_sentences(p["context"].strip()) for p in article["paragraphs"]]
    questions = [(i, qa["question"].strip(), qa["answers"][0]) for i, p in enumerate(article["paragraphs"]) for qa in p["qas"]]
    by_kind: dict[str, set[str]] = {}
    for _, _, answer in questions:
        by_kind.setdefault(kind(answer["text"]), set()).add(answer["text"])

    def premise(sentences: list[str], i: int) -> str:
        """The sentence alone or with a neighbour, as the checker sees it."""
        choices = [sentences[i]]
        if i > 0:
            choices.append(" ".join(sentences[i - 1 : i + 1]))
        if i + 1 < len(sentences):
            choices.append(" ".join(sentences[i : i + 2]))
        return Passage(id="", title=title, text=rng.choice(choices)).titled()

    pairs = []
    for p, question, answer in rng.sample(questions, min(QUESTIONS_PER_ARTICLE, len(questions))):
        sentences, gold = paragraphs[p], answer["text"]
        # The sentence that holds the marked answer, found by its position in the paragraph.
        position, home = 0, None
        for i, sentence in enumerate(sentences):
            position = article["paragraphs"][p]["context"].find(sentence, position)
            if position <= answer["answer_start"] < position + len(sentence):
                home = i
                break
        if home is None or not contains(sentences[home], gold):
            continue
        backing = premise(sentences, home)

        def say(text: str) -> str:
            options = [text, as_statement(question, text) or text]
            if text != gold:
                options.append(sentences[home].replace(gold, text))
            else:
                options.append(sentences[home])
            return rng.choice(options)

        wrong = [a for a in by_kind[kind(gold)] if not contains(a, gold) and not contains(gold, a)]
        nearby = [a for a in wrong if contains(backing, a)]
        pairs.append((backing, with_question(question, say(gold)), "entailment"))
        if wrong:
            false = rng.choice(nearby if nearby and rng.random() < 0.5 else wrong)
            pairs.append((backing, with_question(question, say(false)), "contradiction"))

        # True, but beside the point.
        others = [i for i in range(len(sentences)) if not contains(sentences[i], gold)]
        if others:
            other = rng.choice(others)
            pairs.append((premise(sentences, other), with_question(question, sentences[other]), "neutral"))
            if rng.random() < 0.5:
                pairs.append((backing, with_question(question, sentences[other]), "neutral"))
        # A passage that does not hold the answer, with a right or a wrong statement.
        elsewhere = [s for s in paragraphs if not any(contains(sentence, gold) for sentence in s)]
        if elsewhere:
            s = rng.choice(elsewhere)
            i = rng.randrange(len(s))
            text = gold if rng.random() < 0.5 or not wrong else rng.choice(wrong)
            pairs.append((premise(s, i), with_question(question, say(text)), "neutral"))
    return pairs


def main() -> None:
    articles = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["data"]
    held = test_articles(articles)
    rng = random.Random(SEED)
    pairs = [pair for a in articles if a["title"] not in held for pair in article_pairs(a, rng)]
    rng.shuffle(pairs)
    with Path(sys.argv[2]).open("w", encoding="utf-8") as out:
        for premise, hypothesis, label in pairs:
            out.write(json.dumps({"premise": premise, "hypothesis": hypothesis, "label": label}, ensure_ascii=False) + "\n")
    print(len(pairs), "pairs from", len(articles) - len(held), "articles")


if __name__ == "__main__":
    main()
