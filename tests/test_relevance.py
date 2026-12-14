from __future__ import annotations

from config import Settings
from search.core.schemas import Book, Enrichment, QueryPlan, SearchHit, SearchResponse
from search.ranking import relevance
from web import _response_payload

SETTINGS = Settings(relevance_bands={"crossencoder": [0.1, 0.3, 0.65]})


def _hit(book_id: str, semantic: float | None) -> SearchHit:
    components = {"fusion": 0.5}
    if semantic is not None:
        components["semantic"] = semantic
    return SearchHit(book=Book(book_id=book_id, title=book_id), enrichment=Enrichment(),
                     score=0.5, relevance=0.5, components=components)


def _assessed(scores: list[float | None], backend: str = "crossencoder") -> list[SearchHit]:
    hits = [_hit(f"b{i}", score) for i, score in enumerate(scores)]
    relevance.assess(hits, backend, SETTINGS)
    return hits


def test_bands_map_reranker_scores_to_levels() -> None:
    levels = [h.relevance_level for h in _assessed([0.9, 0.4, 0.15, 0.02])]
    assert levels == ["high", "medium", "low", "irrelevant"]


def test_unscored_or_unknown_backend_is_unassessed_never_irrelevant() -> None:
    assert [h.relevance_level for h in _assessed([None])] == ["unassessed"]
    assert [h.relevance_level for h in _assessed([0.01], backend="fusion")] == ["unassessed"]


def test_malformed_bands_disable_assessment() -> None:
    bad = Settings(relevance_bands={"crossencoder": [0.5, 0.2, 0.9]})
    assert relevance.bands_for("crossencoder", bad) is None


def test_irrelevant_hits_are_hidden_in_order() -> None:
    hits = _assessed([0.9, 0.02, 0.4])
    assert [h.book.book_id for h in relevance.visible(hits)] == ["b0", "b2"]


def test_nothing_hidden_when_nothing_was_assessed() -> None:
    hits = _assessed([None, None])
    assert relevance.visible(hits) == hits


def test_unread_tail_kept_only_when_the_whole_reranked_head_passed() -> None:
    clean = _assessed([0.9, 0.5, None, None])
    assert len(relevance.visible(clean)) == 4
    mixed = _assessed([0.9, 0.05, None, None])
    assert [h.book.book_id for h in relevance.visible(mixed)] == ["b0"]


def _response(hits: list[SearchHit]) -> SearchResponse:
    return SearchResponse(query="q", plan=QueryPlan(), hits=hits)


def test_payload_filters_before_paging_and_reports_hidden_count() -> None:
    hits = _assessed([0.9, 0.01, 0.8, 0.02, 0.7])
    payload = _response_payload(_response(hits), page=1, page_size=2, total_ms=1,
                                cache_hit=False, diagnostics=False)
    assert [h["book_id"] for h in payload["hits"]] == ["b0", "b2"]
    assert payload["ranked_count"] == 3 and payload["pages"] == 2
    assert payload["relevance"]["hidden_count"] == 2
    assert payload["relevance"]["assessed"] is True
    assert payload["hits"][0]["relevance"] == {"level": "high", "score": 0.9, "percent": 90}
    assert payload["results"] == "relevant"
    assert "hidden_hits" not in payload  # removed results are only sent when asked for


def test_hidden_view_pages_through_removed_hits_in_ranked_order() -> None:
    hits = _assessed([0.9, 0.01, 0.8, 0.02, 0.7, 0.03])
    kwargs = dict(total_ms=1, cache_hit=False, diagnostics=False, include_hidden=True,
                  hidden_view=True)
    first = _response_payload(_response(hits), page=1, page_size=2, **kwargs)
    second = _response_payload(_response(hits), page=2, page_size=2, **kwargs)
    assert first["results"] == "hidden"
    assert [h["book_id"] for h in first["hits"]] == ["b1", "b3"]
    assert [h["book_id"] for h in second["hits"]] == ["b5"]
    assert first["ranked_count"] == 3 and first["pages"] == 2
    assert first["hits"][0]["relevance"]["level"] == "irrelevant"
    assert first["hits"][0]["rank"] is None
    assert first["relevance"]["hidden_count"] == 3


def test_hidden_view_reachable_when_nothing_is_relevant() -> None:
    hits = _assessed([0.02, 0.01])
    kwargs = dict(page=1, page_size=12, total_ms=1, cache_hit=False, diagnostics=False,
                  include_hidden=True)
    relevant = _response_payload(_response(hits), **kwargs)
    assert relevant["hits"] == [] and relevant["pages"] == 0
    assert relevant["relevance"]["hidden_available"] is True
    hidden = _response_payload(_response(hits), hidden_view=True, **kwargs)
    assert [h["book_id"] for h in hidden["hits"]] == ["b0", "b1"]


def test_hidden_view_refused_when_the_server_keeps_removed_hits() -> None:
    hits = _assessed([0.9, 0.01])
    payload = _response_payload(_response(hits), page=1, page_size=12, total_ms=1,
                                cache_hit=False, diagnostics=False, hidden_view=True)
    assert payload["results"] == "relevant"
    assert [h["book_id"] for h in payload["hits"]] == ["b0"]
    assert payload["relevance"]["hidden_available"] is False


def test_show_all_returns_every_hit_with_its_label() -> None:
    hits = _assessed([0.9, 0.01])
    payload = _response_payload(_response(hits), page=1, page_size=12, total_ms=1,
                                cache_hit=False, diagnostics=False, filter_irrelevant=False)
    assert [h["relevance"]["level"] for h in payload["hits"]] == ["high", "irrelevant"]
    assert payload["relevance"]["hidden_count"] == 0
    assert payload["relevance"]["levels"]["irrelevant"] == 1


def test_unassessed_payload_has_no_score() -> None:
    payload = _response_payload(_response(_assessed([None])), page=1, page_size=12,
                                total_ms=1, cache_hit=False, diagnostics=False)
    assert payload["relevance"]["assessed"] is False
    assert payload["hits"][0]["relevance"] == {"level": "unassessed", "score": None,
                                               "percent": None}
