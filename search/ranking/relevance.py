"""How relevant is each result? An absolute judgement, separate from the ranking.

The ranking only says which book is *more* relevant than another. Every query gets a full
page, even one the catalogue cannot answer. Fusion scores do not help with that: they are
normalised so the top candidate is always 1.0. The reranker's score can help, because it
rates each (query, book) pair by itself. bge-reranker's sigmoid is near 0 for an
unrelated pair whatever else is in the shortlist, and the LM Studio judge's P(Yes) means
the same for every query.

The label comes from one of two places:

* The LLM relevance judge (search/ranking/judge.py), when it ran. It answers a stricter
  question than the reranker -- does the book meet *every* requirement of the query? --
  and its P(Yes) is compared with `Settings.relevance_bands["judge"]`. It reads only the
  top `relevance_judge_top_k` hits; the rest are left unassessed rather than labelled
  from the reranker, whose scale and question are different.
* Otherwise, the `semantic` component alone (the reranker score), compared with the
  per-backend bands from `Settings.relevance_bands`:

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

# The judge's scale is a probability, the same on every machine and for every query, so
# its bands have a built-in default: a `relevance_bands` override that leaves "judge" out
# must not quietly switch judge labels off.
JUDGE_BANDS = [0.20, 0.50, 0.80]


def bands_for(backend: str, settings: Settings = default_settings
              ) -> tuple[float, float, float] | None:
    """(minimum, medium, high) for a backend, or None when it has no calibrated scale."""
    raw = settings.relevance_bands.get(backend)
    if raw is None and backend == "judge":
        raw = JUDGE_BANDS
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
           settings: Settings = default_settings,
           judged: dict[str, float | None] | None = None) -> None:
    """Label every hit in place.

    `judged` maps book_id to the judge's P(Yes) for the hits it read. When it holds at
    least one verdict, the judge decides: judged hits are labelled on its scale and every
    other hit is unassessed. When it holds none (no judge, or every call failed), the
    labels come from the reranker score as before.
    """
    if judged and any(value is not None for value in judged.values()):
        bands = bands_for("judge", settings)
        if bands is not None:
            for hit in hits:
                score = judged.get(hit.book.book_id)
                hit.relevance_level = level(score, bands)
                hit.relevance_score = score
                hit.relevance_source = "judge" if score is not None else ""
            return
    bands = bands_for(backend, settings)
    for hit in hits:
        score = hit.components.get("semantic")
        hit.relevance_level = level(score, bands)
        assessed = hit.relevance_level != "unassessed"
        hit.relevance_score = score if assessed else None
        hit.relevance_source = backend if assessed else ""


def direct_match(hits: list[SearchHit]) -> bool | None:
    """Did any result answer the query outright (labelled high or medium)?

    None when nothing was assessed, so there is no evidence either way. False means the
    best the catalogue offers are partial matches, which the reader should be told.
    """
    assessed = [hit for hit in hits if hit.relevance_level != "unassessed"]
    if not assessed:
        return None
    return any(hit.relevance_level in ("high", "medium") for hit in assessed)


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
