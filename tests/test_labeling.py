from types import SimpleNamespace

import numpy as np
import pytest

from aegis.labeling import NLILabeler, windows
from aegis.schemas import Claim, Label, Passage

SCORES = {"c": [5, 0, 0], "e": [0, 5, 0], "n": [0, 0, 5]}


class FakeNLI:
    """Scores each premise by its last letter: c(ontradiction), e(ntailment) or n(eutral)."""

    config = SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})

    def predict(self, pairs, **kwargs):
        return np.array([SCORES[premise[-1]] for premise, _ in pairs], dtype=float)


def label(*texts):
    passages = [Passage(id=str(i), text=t) for i, t in enumerate(texts)]
    [checked], usage = NLILabeler(FakeNLI(), 0.9, 0.9).label([Claim(text="x", question="x?", sentence=0)], [passages])
    assert usage.calls == 0
    return checked.label, checked.evidence_id


@pytest.mark.parametrize(
    "texts, expected",
    [
        (["n", "e"], (Label.SUPPORTED, "1")),
        (["c", "n"], (Label.CONTRADICTED, "0")),
        (["n", "n"], (Label.INSUFFICIENT, None)),
        (["c", "e"], (Label.SUPPORTED, "1")),  # support anywhere outweighs a contradiction
        (["n", "c"], (Label.INSUFFICIENT, None)),  # only the closest passage may contradict
    ],
)
def test_nli_label(texts, expected):
    assert label(*texts) == expected


def test_windows_are_sentences_and_pairs_with_the_title():
    passage = Passage(id="1", title="T", text="One. Two. Three.")
    assert windows(passage) == ["T. One.", "T. Two.", "T. Three.", "T. One. Two.", "T. Two. Three."]
