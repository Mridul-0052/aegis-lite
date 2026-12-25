import json
from pathlib import Path

import pytest

from evaluation import run
from evaluation.build_dataset import build, gradable, stands_alone
from evaluation.metrics import bootstrap_ci, is_correct, mcnemar_p, summarise

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize(
    "answer, gold, expected",
    [
        ("It opened in 1889.", ["1889"], True),
        ("It opened in 18890.", ["1889"], False),
        ("About 1,500 people", ["1500"], True),
        ("Gödel proved it", ["Godel"], True),
        ("The Beatles", ["the Beatles"], True),
        ("He made 5 tackles", ["five"], True),
        ("Anything", ["the"], False),
    ],
)
def test_is_correct(answer, gold, expected):
    assert is_correct(answer, gold) is expected


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_p(3, 3) == 1.0


def test_bootstrap_interval_brackets_the_mean():
    low, high = bootstrap_ci([1] * 20 + [0] * 80)
    assert 0.1 < low < 0.2 < high < 0.3


def row(original, final, label, gold="yes", error=None):
    usage = {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.01}
    return {
        "gold": [gold], "original": original, "final": final, "grounded": "yes", "error": error,
        "claims": [{"label": label}], "gold_passage": "p", "retrieved": ["p"],
        "answer_usage": usage, "verify_usage": usage, "grounded_usage": usage,
        "answer_seconds": 1.0, "verify_seconds": 2.0, "grounded_seconds": 1.5,
    }  # fmt: skip


def test_summary_counts_fixes_and_breaks():
    m = summarise(
        [
            row("no", "yes", "contradicted"),  # fixed
            row("yes", "no", "contradicted"),  # broken
            row("yes", "yes", "supported"),
            row("no", "no", "supported"),  # missed
            row("yes", "yes indeed", "insufficient_evidence"),  # edited, still right
        ]
    )
    assert m["accuracy_before"] == m["accuracy_after"] == 0.6
    assert (m["wrong_answers_fixed"], m["right_answers_broken"]) == (1, 1)
    assert m["false_correction_rate"] == pytest.approx(1 / 3)
    assert m["fix_rate"] == 0.5
    assert m["right_answers_edited"] == 2
    assert m["flag_recall"] == 0.5
    assert m["false_flag_rate"] == pytest.approx(2 / 3)


def test_summary_when_every_answer_was_wrong():
    assert summarise([row("no", "no", "supported")])["false_correction_rate"] is None


def test_question_filters():
    assert stands_alone("Who designed the famous Eiffel Tower building?")
    assert not stands_alone("What did he do after leaving Paris?")
    assert not stands_alone("What is the name of the tower?")
    assert not gradable(["a very long answer that cannot match"])


def test_splits_share_no_articles():
    splits = {}
    for name in ("dev", "heldout"):
        splits[name] = [json.loads(line) for line in (DATA / f"{name}.jsonl").open(encoding="utf-8")]
    assert not {r["article"] for r in splits["dev"]} & {r["article"] for r in splits["heldout"]}
    assert not {r["id"] for r in splits["dev"]} & {r["id"] for r in splits["heldout"]}


def test_failed_verification_keeps_the_answer(retriever):
    from aegis.labeling import LLMLabeler
    from aegis.pipeline import Aegis

    from .conftest import ScriptedLLM

    llm = ScriptedLLM()
    result = run.verified(Aegis(llm, retriever, LLMLabeler(llm)), "q", "An answer.")
    assert result["final"] == "An answer."
    assert result["error"]


def test_build_is_deterministic():
    article = {
        "title": "Some_Place",
        "paragraphs": [{"context": " Text ", "qas": [{"id": "1", "question": "Who founded the town of Some Place?", "answers": [{"text": "Ann"}]}]}],
    }
    corpus, splits = build([article])
    assert corpus == [{"id": "Some_Place#0", "title": "Some Place", "text": "Text"}]
    assert build([article]) == (corpus, splits)
