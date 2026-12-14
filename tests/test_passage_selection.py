"""Semantic passage selection: the reranker reads the part of the book about the query."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from config import Settings
from search.core.schemas import Book, IndexedBook, QueryPlan
from search.engine import SearchEngine
from search.ranking.rerank import _passage
from search.retrieval.retrieve import Retriever

OPENING = "জ্যাক মা একজন চীনা ব্যবসায়ী। " * 40  # well past the 900-char flap budget
DEEP = "শত প্রতিকূলতা মোকাবিলা করে পৌঁছেছেন সাফল্যের শিখরে।"


def _record(description: str = OPENING + DEEP) -> IndexedBook:
    return IndexedBook(book=Book(book_id="b1", title="জ্যাক মা", author="নেসার আমিন",
                                 description=description))


def test_flap_opening_misses_deep_evidence_by_default() -> None:
    assert DEEP not in _passage(_record(), Settings())


def test_selected_chunk_replaces_the_flap_opening() -> None:
    record = SearchEngine._record_with_passage(_record(), None, (DEEP, "description"))
    passage = _passage(record, Settings())
    assert "বিবরণ (ফ্ল্যাপের অংশ): " + DEEP in passage
    assert OPENING[:30] not in passage


def test_selected_chunk_has_its_own_budget_and_label() -> None:
    long_chunk = "ক" * 3000
    record = _record().model_copy(update={"rerank_text": long_chunk,
                                          "rerank_source": "table_of_contents"})
    passage = _passage(record, Settings(rerank_passage_chars=1200))
    assert "সূচিপত্রের অংশ: " + "ক" * 1200 in passage
    assert "ক" * 1201 not in passage


def test_selection_copies_and_is_never_serialised() -> None:
    original = _record()
    chosen = SearchEngine._record_with_passage(original, None, (DEEP, "description"))
    assert original.rerank_text == ""
    assert "rerank_text" not in chosen.model_dump()


def test_without_selection_the_old_dense_excerpt_rule_still_applies() -> None:
    candidate = SimpleNamespace(evidence=[])
    assert SearchEngine._record_with_passage(_record(), candidate).rerank_text == ""


# ---------------------------------------------------------------- retriever


class _Embedder:
    def __init__(self):
        self.calls = 0

    def embed_query(self, text):
        self.calls += 1
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class _Vector:
    def search(self, vector, k, filters=None):
        return []

    def best_passages(self, vector, book_ids):
        return {book_id: ("text", "description") for book_id in book_ids}


def _retriever(vector=None, embedder=None) -> Retriever:
    return Retriever(lexical=None, vector=vector, graph=None, embedder=embedder,
                     understanding=None, settings=Settings())


def test_query_is_embedded_once_for_retrieval_and_selection() -> None:
    embedder = _Embedder()
    retriever = _retriever(_Vector(), embedder)
    plan = QueryPlan(raw_query="প্রতিকূলতার মধ্যেও অনুপ্রেরণা দেয় এমন বই")
    retriever._dense(plan)
    assert retriever.best_passages(plan, ["b1"]) == {"b1": ("text", "description")}
    assert embedder.calls == 1


def test_no_dense_index_means_no_selection() -> None:
    assert _retriever().best_passages(QueryPlan(raw_query="q"), ["b1"]) == {}


# ---------------------------------------------------------------- engine


def _engine(mode: str, retriever) -> SearchEngine:
    engine = SearchEngine.__new__(SearchEngine)
    engine.settings = Settings(rerank_passage_selection=mode)
    engine.retriever = retriever
    return engine


def test_first_mode_skips_selection() -> None:
    engine = _engine("first", _retriever(_Vector(), _Embedder()))
    assert engine._selected_passages(QueryPlan(raw_query="q"),
                                     [SimpleNamespace(book_id="b1")]) == {}


def test_failed_selection_falls_back_quietly() -> None:
    broken = SimpleNamespace(best_passages=lambda plan, ids: 1 / 0)
    engine = _engine("semantic", broken)
    assert engine._selected_passages(QueryPlan(raw_query="q"),
                                     [SimpleNamespace(book_id="b1")]) == {}


# ---------------------------------------------------------------- LanceDB


def test_vector_index_returns_each_books_closest_passage(tmp_path) -> None:
    lancedb = pytest.importorskip("lancedb")
    from search.indexing.dense_index import VectorIndex, _arrow_schema

    def row(row_id, book_id, kind, text, vector):
        return {"id": row_id, "book_id": book_id, "kind": kind, "text": text,
                "source_field": "description", "fingerprint": "", "author_id": "",
                "publisher": "", "language": "bn", "publish_year": 0, "genres": [],
                "subjects": [], "periods": [], "places": [], "vector": vector}

    rows = [
        row("a", "b1", "book", "metadata", [1.0, 0.0, 0.0]),  # not a passage: skipped
        row("a0", "b1", "passage", "opening", [0.0, 1.0, 0.0]),
        row("a1", "b1", "passage", "deep", [0.9, 0.1, 0.0]),
        row("c0", "b2", "passage", "other book", [0.0, 0.0, 1.0]),
        row("d0", "b3", "passage", "not shortlisted", [1.0, 0.0, 0.0]),
    ]
    table = lancedb.connect(tmp_path).create_table("books", data=rows, schema=_arrow_schema(3))
    found = VectorIndex(table).best_passages(np.array([1.0, 0.0, 0.0], dtype=np.float32),
                                             ["b1", "b2"])
    assert found == {"b1": ("deep", "description"), "b2": ("other book", "description")}
