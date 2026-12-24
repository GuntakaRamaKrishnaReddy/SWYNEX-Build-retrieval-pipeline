"""Local TF-IDF retrieval over supplied fictional practice records."""
from __future__ import annotations
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REQUIRED_FIELDS = ("document_id", "section", "text", "question", "expected_answer")
TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)

@dataclass(frozen=True)
class Chunk:
    document_id: str
    section: str
    text: str
    question: str
    expected_answer: str
    chunk_id: str

def tokenize(value: str) -> list[str]:
    return TOKEN_RE.findall((value or "").lower())

def load_records(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in REQUIRED_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing))
        return list(reader)

def build_chunks(records: Iterable[dict], max_words: int = 80) -> list[Chunk]:
    """One short text chunk per record; long text is split with no overlap."""
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    chunks = []
    for row_num, row in enumerate(records, start=1):
        values = {key: (row.get(key) or "").strip() for key in REQUIRED_FIELDS}
        if not values["document_id"] or not values["text"]:
            continue
        words = values["text"].split()
        pieces = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
        for part_num, piece in enumerate(pieces, start=1):
            chunks.append(Chunk(
                document_id=values["document_id"], section=values["section"],
                text=piece, question=values["question"],
                expected_answer=values["expected_answer"],
                chunk_id=f'{values["document_id"]}#{part_num}'
            ))
    return chunks

class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Cannot build an index without valid text chunks")
        self.chunks = chunks
        self.documents = [tokenize(" ".join([c.section, c.text, c.question])) for c in chunks]
        self.df = Counter()
        for tokens in self.documents:
            self.df.update(set(tokens))
        self.n = len(self.documents)
        self.idf = {term: math.log((1 + self.n) / (1 + count)) + 1
                    for term, count in self.df.items()}
        self.vectors = [self._vector(tokens) for tokens in self.documents]

    def _vector(self, tokens):
        counts = Counter(tokens)
        return {term: (1 + math.log(freq)) * self.idf.get(term, 0.0)
                for term, freq in counts.items() if term in self.idf}

    @staticmethod
    def _cosine(a, b):
        if not a or not b:
            return 0.0
        dot = sum(value * b.get(term, 0.0) for term, value in a.items())
        norm_a = math.sqrt(sum(value * value for value in a.values()))
        norm_b = math.sqrt(sum(value * value for value in b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def search(self, query: str, top_k: int = 3, min_score: float = 0.35):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = self._vector(tokenize(query))
        ranked = [(self._cosine(query_vector, vector), chunk)
                  for chunk, vector in zip(self.chunks, self.vectors)]
        ranked.sort(key=lambda item: (-item[0], item[1].document_id, item[1].chunk_id))
        return [
            {"score": round(score, 4), "document_id": chunk.document_id,
             "section": chunk.section, "chunk_id": chunk.chunk_id,
             "excerpt": chunk.text, "question": chunk.question,
             "expected_answer": chunk.expected_answer}
            for score, chunk in ranked[:top_k] if score >= min_score
        ]

def answer_from_retrieval(results: list[dict]) -> str:
    """Return supplied reference answer only when retrieval found a supported match."""
    if not results:
        return "I could not find a sufficiently relevant passage in the supplied documents."
    return results[0]["expected_answer"] or (
        "A relevant passage was found, but no reference answer is available."
    )
