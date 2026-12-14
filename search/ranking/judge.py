"""An LLM relevance judge: does this book meet *every* requirement of the query?

The reranker answers "how close is this book to the query?". That is the right question
for ordering, and the wrong one for a label. A cross-encoder rewards shared names and
topics, so for "রবীন্দ্রনাথের বিজ্ঞান কল্পকাহিনি" a non-fiction book about Rabindranath
and science scores like a strong match, although the query asked for science fiction by
him. A score cut-off cannot repair that without labelled data to set it, and even then it
is one number for every kind of query.

So the label is decided by a different question, put to the local chat model one book at
a time:

    Does this book meet every requirement of the query (author, kind of book, subject,
    period, ...)? Yes or No.

This is the zero-shot "LLM as relevance judge" set-up (Thomas et al., 2024; UMBRELA,
Upadhyay et al., 2024). It needs no training data and no tuned cut-off: the model's
answer *is* the decision, and P(Yes) is a probability on a fixed scale, the same for
every query. The default bands in `Settings.relevance_bands["judge"]` follow that scale
rather than any fitted data: 0.5 is the model's own decision boundary, and the other two
mark a confident Yes and a confident No.

The judge only labels. The ranking still comes from retrieval and the reranker, and it is
not changed here. It runs on the top `relevance_judge_top_k` hits, which is what a reader
sees first; books below that are left unassessed rather than given a label from a
different scale.

The mechanics -- logprob reading, the 0-10 fallback, the circuit breaker, the cache, the
shared prompt prefix -- are `rerank2.LMStudioReranker`'s. Only the questions differ, and
P(Yes) is used as it is instead of being spread out with a temperature for blending.
"""

from __future__ import annotations

import logging

from config import Settings, settings as default_settings
from search.core.schemas import IndexedBook
from search.llm import LMStudio
from search.ranking.rerank2 import _GROUNDING, LMStudioReranker, _sigmoid

log = logging.getLogger(__name__)

# What "every requirement" means, spelled out. Without the examples a small model treats
# a shared name as a match: "a book about Rabindranath" for "Rabindranath's novels".
_REQUIREMENTS = (
    "First work out every requirement the query states. Typical ones: the author "
    "(in Bengali, 'X-এর বই' or 'X-এর উপন্যাস' means a book written by X); the kind of "
    "book (novel, story, poetry, science fiction, biography, textbook, guide, ...); the "
    "subject; a period, place or audience. The book is a match only if its record shows "
    "that it meets every one of them. A book that is only about the same person or "
    "topic, but is a different kind of book, or is by a different author than the one "
    "asked for, is NOT a match. A book that covers the subject only in passing is NOT a "
    "match."
)

JUDGE_SYSTEM = (
    "You check search results for a Bengali book search engine. "
    "You are shown one search query and one book. "
    f"{_REQUIREMENTS} "
    f"{_GROUNDING} "
    "Answer with exactly one word: Yes or No."
)
JUDGE_QUESTION = (
    "এই বইটি কি প্রশ্নের প্রতিটি শর্ত (লেখক, বইয়ের ধরন, বিষয় ইত্যাদি) পূরণ করে? "
    "Yes বা No।"
)

GRADE_SYSTEM = (
    "You check search results for a Bengali book search engine. "
    f"{_REQUIREMENTS} "
    f"{_GROUNDING} "
    "Rate on a 0-10 scale how fully the book meets the query's requirements "
    "(10 = meets every requirement, 5 = meets some but not all, 0 = meets none). "
    "Reply with the number only."
)
GRADE_QUESTION = (
    "০ থেকে ১০ স্কেলে বইটি প্রশ্নের শর্তগুলো কতটা পূরণ করে? শুধু সংখ্যাটি লেখো।"
)


class RelevanceJudge(LMStudioReranker):
    """P(the book meets every requirement of the query), one book per call."""

    name = "judge"
    judge_system = JUDGE_SYSTEM
    judge_question = JUDGE_QUESTION
    grade_system = GRADE_SYSTEM
    grade_question = GRADE_QUESTION

    def judge(self, query: str, records: list[IndexedBook]) -> list[float | None]:
        """One probability per record, None where the book could not be judged.

        Unlike `score`, a partial answer is kept: a label is per book, so one failed call
        costs that book its label and nothing else. Never raises.
        """
        if not records:
            return []
        try:
            verdicts = self.llm.map_parallel(
                lambda record: self._cached(query, record), list(records)
            )
        except Exception as exc:  # noqa: BLE001 - labelling must never take a search down
            log.warning("relevance judge raised (%s) -- labels fall back to the reranker", exc)
            return [None] * len(records)
        return [None if value is None else max(0.0, min(1.0, float(value)))
                for value in verdicts]

    def _from_log_odds(self, log_odds: float) -> float:
        # P(Yes) / (P(Yes) + P(No)), unspread: a probability, not a ranking signal.
        return _sigmoid(log_odds)


def make_judge(settings: Settings = default_settings,
               llm: LMStudio | None = None) -> RelevanceJudge | None:
    """The configured judge, or None (labels then come from the reranker). Never raises."""
    if settings.relevance_judge != "lmstudio":
        return None
    if llm is None:
        log.warning("relevance_judge='lmstudio' but LM Studio is unavailable -- relevance "
                    "labels will come from the reranker score")
        return None
    try:
        return RelevanceJudge(llm, settings)
    except Exception as exc:  # noqa: BLE001
        log.warning("relevance judge unavailable (%s) -- labels come from the reranker", exc)
        return None
