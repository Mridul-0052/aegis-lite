import pytest

from aegis.labeling import LLMLabeler
from aegis.llm import LLMError
from aegis.pipeline import Aegis
from aegis.schemas import Label
from aegis.text import split_sentences

from .conftest import ScriptedLLM

QUESTION = "When was the Eiffel Tower completed?"
ANSWER = "The Eiffel Tower was completed in 1899.  It stands in Paris."
CLAIMS = {
    "claims": [
        {"text": "The Eiffel Tower was completed in 1899.", "question": "When was it completed?", "sentence": 0},
        {"text": "The Eiffel Tower stands in Paris.", "question": "Where is it?", "sentence": 1},
    ]
}


def verdict(claim, label, evidence_id):
    return {"claim": claim, "label": label, "evidence_id": evidence_id}


FLAG_FIRST = {"verdicts": [verdict(0, "contradicted", "eiffel"), verdict(1, "supported", "eiffel")]}


def make(retriever, *replies):
    llm = ScriptedLLM(*replies)
    return Aegis(llm, retriever, LLMLabeler(llm), top_k=2), llm


def test_only_the_flagged_sentence_changes(retriever):
    aegis, llm = make(
        retriever,
        CLAIMS,
        FLAG_FIRST,
        {"statement": "The Eiffel Tower was completed in 1889."},
        {"verdicts": [verdict(0, "supported", "eiffel")]},
    )
    result = aegis.verify(QUESTION, ANSWER)
    assert result.final_answer == "The Eiffel Tower was completed in 1889. It stands in Paris."
    assert [e.sentence for e in result.edits] == [0]
    assert result.edits[0].evidence_id == "eiffel"
    assert "1899" not in llm.prompts[2]  # The correction step must not see the wrong claim.
    assert result.usage.calls == 4
    assert result.usage.cost_usd == pytest.approx(0.004)
    assert set(result.seconds) == {"extract", "retrieve", "label", "correct"}


def test_other_claims_in_an_edited_sentence_are_kept(retriever):
    claims = {"claims": [c | {"sentence": 0} for c in CLAIMS["claims"]]}
    aegis, _ = make(
        retriever,
        claims,
        FLAG_FIRST,
        {"statement": "The Eiffel Tower was completed in 1889"},
        {"verdicts": [verdict(0, "supported", "eiffel")]},
    )
    result = aegis.verify(QUESTION, "The Eiffel Tower was completed in 1899 in Paris.")
    assert result.final_answer == "The Eiffel Tower was completed in 1889. The Eiffel Tower stands in Paris."


def test_supported_answer_is_returned_unchanged_without_a_correction_call(retriever):
    aegis, llm = make(
        retriever,
        CLAIMS,
        {"verdicts": [verdict(0, "supported", "eiffel"), verdict(1, "supported", "eiffel")]},
    )
    result = aegis.verify(QUESTION, ANSWER)
    assert result.final_answer == ANSWER
    assert not result.flagged
    assert len(llm.prompts) == 2


def test_correction_that_fails_the_check_is_dropped(retriever):
    aegis, _ = make(
        retriever,
        CLAIMS,
        FLAG_FIRST,
        {"statement": "The Eiffel Tower was completed in 1950."},
        {"verdicts": [verdict(0, "contradicted", "eiffel")]},
    )
    result = aegis.verify(QUESTION, ANSWER)
    assert result.final_answer == ANSWER
    assert result.edits == []
    assert result.rejected_edits[0].reason == "contradicted"


def test_missing_evidence_keeps_the_answer_but_still_flags_it(retriever):
    aegis, _ = make(retriever, CLAIMS, FLAG_FIRST, {"statement": None})
    result = aegis.verify(QUESTION, ANSWER)
    assert result.final_answer == ANSWER
    assert result.flagged


def test_answer_without_claims_passes_through(retriever):
    aegis, _ = make(retriever, {"claims": []})
    assert aegis.verify(QUESTION, "I am not sure.").final_answer == "I am not sure."


def test_claims_with_a_bad_sentence_number_are_ignored(retriever):
    aegis, _ = make(retriever, {"claims": [{"text": "x", "question": "x?", "sentence": 9}]})
    assert aegis.verify(QUESTION, ANSWER).claims == []


def test_model_failure_is_raised(retriever):
    aegis, _ = make(retriever)
    with pytest.raises(LLMError):
        aegis.verify(QUESTION, ANSWER)


def test_verdict_citing_unseen_evidence_becomes_insufficient(retriever):
    aegis, _ = make(
        retriever,
        {"claims": CLAIMS["claims"][:1]},
        {"verdicts": [verdict(0, "supported", "made-up")]},
        {"statement": None},
    )
    claim = aegis.verify(QUESTION, ANSWER).claims[0]
    assert claim.label is Label.INSUFFICIENT and claim.evidence_id is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("It rose by 3.5 percent. Then it fell.", ["It rose by 3.5 percent.", "Then it fell."]),
        ("Dr. Smith met J. K. Rowling. They spoke.", ["Dr. Smith met J. K. Rowling.", "They spoke."]),
        ("", []),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected
