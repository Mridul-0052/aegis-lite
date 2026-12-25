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
