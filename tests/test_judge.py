from __future__ import annotations

import math
from types import SimpleNamespace

from config import Settings
from search.core.schemas import Book, Enrichment, IndexedBook, SearchHit
from search.engine import SearchEngine
from search.ranking.judge import JUDGE_QUESTION, RelevanceJudge, make_judge
from search.ranking.rerank2 import LMStudioReranker


def _choice(p_yes: float):
    """A chat completion whose first token is Yes with probability p_yes."""
    top = [SimpleNamespace(token="Yes", logprob=math.log(p_yes)),
           SimpleNamespace(token="No", logprob=math.log(1 - p_yes))]
    position = SimpleNamespace(top_logprobs=top)
    return SimpleNamespace(logprobs=SimpleNamespace(content=[position]),
                           message=SimpleNamespace(content="Yes"))


class _FakeLLM:
    """Answers from a {title: P(Yes)} table; a missing title is a failed call."""

    chat_model_param = "test-model"

    def __init__(self, answers: dict[str, float]):
        self.answers = answers
        self.prompts: list[tuple[str, str]] = []
        self.client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=self._create)))

    def _create(self, **kwargs):
        system, user = (m["content"] for m in kwargs["messages"])
        self.prompts.append((system, user))
        for title, p_yes in self.answers.items():
            if f"শিরোনাম: {title}" in user:
                return SimpleNamespace(choices=[_choice(p_yes)])
        raise ValueError("bad request")

    @staticmethod
    def map_parallel(fn, items, workers=None):
        return [fn(item) for item in items]


def _record(book_id: str, title: str) -> IndexedBook:
    return IndexedBook(book=Book(book_id=book_id, title=title), enrichment=Enrichment())


SETTINGS = Settings(lmstudio_rerank_failure_limit=10)


def test_judge_returns_the_yes_probability_unspread() -> None:
    judge = RelevanceJudge(_FakeLLM({"ক": 0.9, "খ": 0.05}), SETTINGS)
    verdicts = judge.judge("প্রশ্ন", [_record("b1", "ক"), _record("b2", "খ")])
    assert [round(v, 3) for v in verdicts] == [0.9, 0.05]
    # The reranker spreads the same answer out with its temperature, for blending.
    reranker = LMStudioReranker(_FakeLLM({"ক": 0.9}), SETTINGS)
    assert 0.5 < reranker.score("প্রশ্ন", [_record("b1", "ক")])[0] < 0.9


def test_judge_asks_whether_every_requirement_is_met() -> None:
    llm = _FakeLLM({"ক": 0.5})
    RelevanceJudge(llm, SETTINGS).judge("রবীন্দ্রনাথের বিজ্ঞান কল্পকাহিনি", [_record("b1", "ক")])
    system, user = llm.prompts[0]
    assert "every requirement" in system and "different kind of book" in system
    assert user.startswith("প্রশ্ন: রবীন্দ্রনাথের বিজ্ঞান কল্পকাহিনি")
    assert user.endswith(JUDGE_QUESTION)


def test_a_failed_call_costs_only_that_book() -> None:
    judge = RelevanceJudge(_FakeLLM({"ক": 0.8}), SETTINGS)
    verdicts = judge.judge("প্রশ্ন", [_record("b1", "ক"), _record("b2", "অজানা")])
    assert round(verdicts[0], 3) == 0.8 and verdicts[1] is None


def test_judge_that_raises_gives_no_verdicts() -> None:
    llm = _FakeLLM({})
    llm.map_parallel = lambda fn, items, workers=None: 1 / 0
    assert RelevanceJudge(llm, SETTINGS).judge("প্রশ্ন", [_record("b1", "ক")]) == [None]


def test_make_judge_needs_lm_studio_and_the_setting() -> None:
    assert make_judge(Settings(relevance_judge="off"), _FakeLLM({})) is None
    assert make_judge(Settings(relevance_judge="lmstudio"), None) is None
    assert isinstance(make_judge(Settings(relevance_judge="lmstudio"), _FakeLLM({})),
                      RelevanceJudge)


def test_engine_judges_the_top_hits_on_the_reranker_passage_and_typed_query() -> None:
    engine = SearchEngine.__new__(SearchEngine)
    engine.settings = Settings(relevance_judge_top_k=2)
    engine.records = {f"b{i}": _record(f"b{i}", f"বই{i}") for i in range(3)}
    seen = {}

    def judge(query, records):
        seen["query"], seen["records"] = query, records
        return [0.9, 0.1]

    engine.judge = SimpleNamespace(judge=judge)
    hits = [SearchHit(book=engine.records[f"b{i}"].book, enrichment=Enrichment(),
                      score=1.0, relevance=1.0) for i in range(3)]
    with_passage = engine.records["b0"].model_copy(update={"rerank_text": "নির্বাচিত অংশ"})
    verdicts = engine._judge("রবীন্দ্রনাথের বই", hits, [with_passage])
    assert verdicts == {"b0": 0.9, "b1": 0.1}
    assert seen["query"] == "রবীন্দ্রনাথের বই"
    assert seen["records"][0].rerank_text == "নির্বাচিত অংশ"  # what the reranker read
    assert seen["records"][1] is engine.records["b1"]
