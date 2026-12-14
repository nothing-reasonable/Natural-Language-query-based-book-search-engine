"""How relevant is each result? An absolute judgement, separate from the ranking.

The ranking only says which book is *more* relevant than another. Every query gets a full
page, even one the catalogue cannot answer. Fusion scores do not help with that: they are
normalised so the top candidate is always 1.0. The reranker's score can help, because it
rates each (query, book) pair by itself. bge-reranker's sigmoid is near 0 for an
unrelated pair whatever else is in the shortlist, and the LM Studio judge's P(Yes) means
the same for every query.

So the label comes from the `semantic` component alone, compared with per-backend bands
from `Settings.relevance_bands`:

    score >= high      -> "high"
    score >= medium    -> "medium"
    score >= minimum   -> "low"
    score <  minimum   -> "irrelevant"   (hidden by default in the reader app)
    no reranker score  -> "unassessed"

A book with no reranker score is never called irrelevant: either reranking was off or
failed, or the book was in the unread tail of a partial (CPU) rerank. Nothing was measured
for it, so nothing is claimed about it. `visible` decides what to do with such books.

Labelling never changes the order, and the engine never drops a hit. Evaluation and the
CLI still see the full ranking. Filtering is a presentation decision, made in `web.py`.
"""

from __future__ import annotations

import logging

from config import Settings, settings as default_settings
from search.core.schemas import SearchHit

log = logging.getLogger(__name__)

SHOWN = frozenset({"high", "medium", "low"})


def bands_for(backend: str, settings: Settings = default_settings
              ) -> tuple[float, float, float] | None:
    """(minimum, medium, high) for a backend, or None when it has no calibrated scale."""
    raw = settings.relevance_bands.get(backend)
    if raw is None:
        return None
    if len(raw) != 3 or not (0.0 <= raw[0] <= raw[1] <= raw[2] <= 1.0):
        log.warning("relevance_bands[%r] must be three ascending values in 0..1, got %r; "
                    "results will not be assessed", backend, raw)
        return None
    return float(raw[0]), float(raw[1]), float(raw[2])


def level(score: float | None, bands: tuple[float, float, float] | None) -> str:
    if score is None or bands is None:
        return "unassessed"
    minimum, medium, high = bands
    if score >= high:
        return "high"
    if score >= medium:
        return "medium"
    if score >= minimum:
        return "low"
    return "irrelevant"


def assess(hits: list[SearchHit], backend: str,
           settings: Settings = default_settings) -> None:
    """Label every hit in place from its reranker score."""
    bands = bands_for(backend, settings)
    for hit in hits:
        hit.relevance_level = level(hit.components.get("semantic"), bands)


def visible(hits: list[SearchHit]) -> list[SearchHit]:
    """The hits to show by default, in their original order.

    Hits judged irrelevant are dropped. Unassessed hits are handled by case:

    * Nothing was assessed (reranking off or failed). There is no evidence either way, so
      everything is kept. Hiding the whole page would be worse than not filtering.
    * Only the head of the shortlist was reranked (CPU). The unread tail ranks below
      every reranked book. It is kept only if the whole reranked head passed. If even
      some of the head fell below the minimum, the books ranked under it are not shown
      unless the user asks for them.
    """
    assessed = [hit for hit in hits if hit.relevance_level != "unassessed"]
    if not assessed:
        return list(hits)
    head_clean = all(hit.relevance_level in SHOWN for hit in assessed)
    return [
        hit for hit in hits
        if hit.relevance_level in SHOWN
        or (hit.relevance_level == "unassessed" and head_clean)
    ]
