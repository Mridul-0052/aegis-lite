import difflib
import html
import re


def split_sentences(text: str) -> list[str]:
    """Split after . ! or ? when a capital letter or digit follows, except after common abbreviations."""
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9])", text.strip())
    sentences: list[str] = []
    for part in parts:
        if sentences and re.search(r"\b(?:[A-Z]|Dr|Mr|Mrs|Ms|St|Jr|Sr|vs|No|c|ca)\.$", sentences[-1]):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return [s for s in sentences if s]


def mark_changes(before: str, after: str) -> tuple[str, str]:
    """Both answers as HTML, with the words that differ highlighted."""
    old, new = before.split(), after.split()
    sides: tuple[list[str], list[str]] = ([], [])
    for kind, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        for side, words, name in ((sides[0], old[a:b], "removed"), (sides[1], new[c:d], "added")):
            if words:
                text = html.escape(" ".join(words))
                side.append(text if kind == "equal" else f'<mark class="{name}">{text}</mark>')
    return " ".join(sides[0]), " ".join(sides[1])
