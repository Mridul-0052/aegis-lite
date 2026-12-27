import random

from training.build_pairs import article_pairs, as_statement, kind

ARTICLE = {
    "title": "Towers",
    "paragraphs": [
        {
            "context": "The Eiffel Tower was finished in 1889. It stands in Paris.",
            "qas": [{"question": "When was the Eiffel Tower finished?", "answers": [{"text": "1889", "answer_start": 33}]}],
        },
        {
            "context": "Tokyo Tower opened in 1958. It is painted orange.",
            "qas": [{"question": "When did Tokyo Tower open?", "answers": [{"text": "1958", "answer_start": 22}]}],
        },
    ],
}


def test_pairs_have_the_right_labels():
    pairs = [pair for seed in range(20) for pair in article_pairs(ARTICLE, random.Random(seed))]
    assert {label for _, _, label in pairs} == {"entailment", "contradiction", "neutral"}
    for premise, hypothesis, label in pairs:
        question, statement = hypothesis.split("? ", 1)
        gold = "1889" if "Eiffel" in question else "1958"
        assert premise.startswith("Towers. ")
        if label == "entailment":
            assert gold in premise and gold in statement
        if label == "contradiction":
            assert gold in premise and gold not in statement
        if label == "neutral":
            assert gold not in premise or gold not in statement


def test_statement_and_kind():
    assert as_statement("Who designed the tower?", "Eiffel") == "Eiffel designed the tower."
    assert as_statement("How tall is it?", "300 m") is None
    assert [kind(a) for a in ("June 1889", "300 m", "Paris", "iron")] == ["year", "number", "name", "phrase"]
