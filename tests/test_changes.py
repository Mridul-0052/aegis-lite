from aegis.text import mark_changes


def test_changed_words_are_highlighted_and_escaped():
    before, after = mark_changes("Built in <b>1899</b>.", "Built in 1889.")
    assert before == 'Built in <mark class="removed">&lt;b&gt;1899&lt;/b&gt;.</mark>'
    assert after == 'Built in <mark class="added">1889.</mark>'


def test_unchanged_answers_have_no_highlight():
    assert mark_changes("Built in 1889.", "Built in 1889.") == ("Built in 1889.", "Built in 1889.")
