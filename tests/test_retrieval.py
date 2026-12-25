import json

import pytest

from aegis.retrieval import chunk, load_corpus


def test_search_ranks_the_relevant_passage_first(retriever):
    found = retriever.search("When was the Eiffel Tower completed?", 2)
    assert found[0].id == "eiffel"
    assert found[0].score > found[1].score


def test_search_with_k_larger_than_the_corpus(retriever):
    assert len(retriever.search("Paris", 50)) == 3


def test_chunk_joins_short_paragraphs_and_splits_long_ones():
    assert chunk("one two\n\nthree", max_words=3) == ["one two three"]
    assert chunk("a b c d e", max_words=2) == ["a b", "c d", "e"]
    assert chunk("a b\n\nc d", max_words=3) == ["a b", "c d"]


def test_load_folder_and_jsonl(tmp_path):
    (tmp_path / "notes.md").write_text("Some text.")
    (tmp_path / "skip.csv").write_text("no")
    assert [p.id for p in load_corpus(tmp_path)] == ["notes.md#0"]

    rows = tmp_path / "docs.jsonl"
    rows.write_text(json.dumps({"id": "1", "title": "T", "text": "Body"}) + "\n")
    assert load_corpus(rows)[0].title == "T"


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        load_corpus(tmp_path)
