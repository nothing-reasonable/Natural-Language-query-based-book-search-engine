"""The web app's latency controls: partial reranking on CPU, length-sorted batches."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings  # noqa: E402
from search.core.schemas import Book, Enrichment, IndexedBook, SearchOptions  # noqa: E402
from search.engine import _tail_after  # noqa: E402
from search.ranking.rerank import CrossEncoderReranker  # noqa: E402
from search.retrieval.fusion import Fused  # noqa: E402
from web import EngineHandle  # noqa: E402


def _record(book_id: str, description: str) -> IndexedBook:
    return IndexedBook(book=Book(book_id=book_id, title=book_id, description=description),
                       enrichment=Enrichment())


def test_tail_follows_head_in_fusion_order_without_semantic_score():
    head = [(Fused(book_id="a", fusion_score=.9), .40, {}),
            (Fused(book_id="b", fusion_score=.8), .25, {})]
    tail = [Fused(book_id="c", fusion_score=.7), Fused(book_id="d", fusion_score=.6)]
    out = _tail_after(head, tail)
    assert [row[0].book_id for row in out] == ["c", "d"]
    assert all(row[1] < .25 for row in out)
    assert out[0][1] > out[1][1]
    assert all("semantic" not in row[2] for row in out)
    assert _tail_after(head, []) == []


def test_length_sorted_batches_return_scores_in_input_order():
    class FakeModel:
        def __init__(self):
            self.seen = []

        def predict(self, pairs, batch_size, show_progress_bar):
            self.seen = [len(p[1]) for p in pairs]
            # Score = the passage's own marker, so misalignment would be visible.
            return [float(p[1].split("x")[0][-1]) / 10 for p in pairs]

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model, reranker.batch_size = FakeModel(), 16
    reranker.model_name, reranker.settings = "fake", Settings()
    records = [_record("b3", "3" + "x" * 300), _record("b1", "1" + "x" * 10),
               _record("b2", "2" + "x" * 100)]
    scores = reranker.score("q", records)
    assert scores == [.3, .1, .2]
    assert reranker.model.seen == sorted(reranker.model.seen)


def _handle(device: str, top_k: int) -> tuple[EngineHandle, object]:
    handle = EngineHandle.__new__(EngineHandle)
    handle.settings = Settings(web_cpu_rerank_top_k=top_k)
    engine = type("Engine", (), {"reranker": type("R", (), {"device": device})()})()
    return handle, engine


def test_cpu_reranker_gets_a_rerank_limit_in_the_web_app():
    handle, engine = _handle("cpu", 16)
    options = handle._engine_options(engine, SearchOptions())
    assert options.rerank_limit == 16
    assert options.shortlist_size == handle.settings.web_ranked_results


def test_gpu_reranker_or_zero_setting_reranks_everything():
    for device, top_k in (("cuda", 16), ("cpu", 0)):
        handle, engine = _handle(device, top_k)
        assert handle._engine_options(engine, SearchOptions()).rerank_limit is None
