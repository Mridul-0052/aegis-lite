"""Load documents, embed them with Sentence Transformers and search them with FAISS."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from .config import ROOT, Settings
from .schemas import Passage

CHUNK_WORDS = 150


class Embedder(Protocol):
    def encode(self, texts: list[str], **kwargs) -> np.ndarray: ...


def chunk(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """Group paragraphs into chunks of at most ``max_words``; split longer paragraphs."""
    chunks: list[str] = []
    current: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        words = paragraph.split()
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        while len(words) > max_words:
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words:]
        current += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_corpus(path: str | Path) -> list[Passage]:
    """Read a .jsonl file of {id, title, text} rows, or a folder of .txt and .md files."""
    path = Path(path)
    if path.is_dir():
        passages = []
        for file in sorted(p for p in path.rglob("*") if p.suffix in {".txt", ".md"}):
            name = file.relative_to(path).as_posix()
            for i, text in enumerate(chunk(file.read_text(encoding="utf-8"))):
                passages.append(Passage(id=f"{name}#{i}", title=file.stem, text=text))
    else:
        with path.open(encoding="utf-8") as f:
            passages = [Passage(**json.loads(line)) for line in f if line.strip()]
    if not passages:
        raise ValueError(f"No documents found in {path}")
    return passages


class Retriever:
    def __init__(self, passages: list[Passage], embedder: Embedder, vectors: np.ndarray | None = None):
        self.passages = passages
        self.embedder = embedder
        self.vectors = self._embed([f"{p.title}. {p.text}" for p in passages]) if vectors is None else vectors
        # Vectors are normalised, so inner product is cosine similarity.
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    def search(self, query: str, k: int) -> list[Passage]:
        scores, rows = self.index.search(self._embed([query]), min(k, len(self.passages)))
        return [self.passages[r].model_copy(update={"score": float(s)}) for s, r in zip(scores[0], rows[0])]


def build_retriever(settings: Settings) -> Retriever:
    from sentence_transformers import SentenceTransformer

    passages = load_corpus(settings.corpus)
    embedder = SentenceTransformer(settings.embedder)

    # Embedding is the slow part, so keep the vectors for this exact corpus and model.
    content = json.dumps([settings.embedder, [[p.title, p.text] for p in passages]])
    key = hashlib.sha256(content.encode()).hexdigest()[:16]
    cache = ROOT / ".cache" / f"{key}.npy"
    if cache.exists():
        return Retriever(passages, embedder, np.load(cache))
    retriever = Retriever(passages, embedder)
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, retriever.vectors)
    return retriever
