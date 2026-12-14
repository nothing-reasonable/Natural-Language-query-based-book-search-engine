"""Fit the relevance bands (`Settings.relevance_bands`) to graded judgements.

For every query in the assessment file, this runs the real search with the whole
shortlist reranked and reads each book's reranker score from the rerank trace. Those
are the exact scores the reader app labels. The scores are then joined with the 0-3
grades:

  minimum  the highest cutoff that still keeps at least (1 - --max-lost) of the books
           graded >= 2. Everything below it is hidden as irrelevant, so this cutoff is
           tuned to protect relevant books first and to hide as much as possible second.
  medium   best separation of grades >= 2 from grades <= 1 (Youden's J).
  high     best separation of grade 3 from grades <= 2 (Youden's J).

Run it on the machine that serves searches, with the reranker backend you deploy:

    python scripts/calibrate_relevance.py
    python scripts/calibrate_relevance.py --assessment eval/reranker/assessment_reviewed.json

It prints the score distribution per grade, the fitted bands and how they would have
split the judged books, and the `.env` line that applies them. A JSON copy goes to
artifacts/relevance_calibration.json. Nothing in the configuration is changed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402


def load_judgements(path: Path) -> tuple[dict[str, dict[str, int]], int, int]:
    """query text -> {book_id: grade}, plus counts of reviewed and unreviewed grades."""
    data = json.loads(path.read_text(encoding="utf-8"))
    judged: dict[str, dict[str, int]] = defaultdict(dict)
    reviewed = unreviewed = 0
    for query in data.get("queries", []):
        if query.get("duplicate_of"):
            continue
        for book in query.get("books", []):
            judgment = book.get("judgment") or {}
            if judgment.get("status") != "graded" or judgment.get("grade") is None:
                continue
            judged[query["query"]][book["book_id"]] = int(judgment["grade"])
            if judgment.get("human_reviewed"):
                reviewed += 1
            else:
                unreviewed += 1
    return dict(judged), reviewed, unreviewed


def collect_scores(judged: dict[str, dict[str, int]], depth: int
                   ) -> tuple[list[tuple[float, int]], str, int]:
    """(reranker score, grade) for every judged book the reranker scored."""
    from search.core.schemas import SearchOptions
    from search.engine import SearchEngine

    use_llm = settings.reranker_backend in {"lmstudio", "llm"}
    engine = SearchEngine.load(settings, use_llm=use_llm)
    pairs: list[tuple[float, int]] = []
    backend = ""
    missing = 0
    options = SearchOptions(trace_rerank=True, rerank=True, shortlist_size=depth, trace=False)
    for number, (query, grades) in enumerate(judged.items(), start=1):
        response = engine.search(query, top_k=depth, options=options)
        if response.rerank is None or not response.rerank.entries:
            raise SystemExit(f"the reranker did not score {query!r}: "
                             f"{response.rerank_fallback or 'no rerank trace'}")
        backend = response.rerank_backend
        scored = {entry.book_id: entry.score for entry in response.rerank.entries}
        for book_id, grade in grades.items():
            if book_id in scored:
                pairs.append((scored[book_id], grade))
            else:
                missing += 1  # outside this index's shortlist; nothing to calibrate with
        print(f"  [{number}/{len(judged)}] {len(scored)} scored  {query}", file=sys.stderr)
    return pairs, backend, missing


def youden(pairs: list[tuple[float, int]], positive_from: int) -> tuple[float, float, float]:
    """The cutoff with the best TPR - FPR for `grade >= positive_from`; (cutoff, tpr, fpr)."""
    positives = [score for score, grade in pairs if grade >= positive_from]
    negatives = [score for score, grade in pairs if grade < positive_from]
    if not positives or not negatives:
        return float("nan"), float("nan"), float("nan")
    best = (-2.0, 0.0, 0.0, 0.0)
    for cutoff in _candidates(pairs):
        tpr = sum(s >= cutoff for s in positives) / len(positives)
        fpr = sum(s >= cutoff for s in negatives) / len(negatives)
        if tpr - fpr > best[0]:
            best = (tpr - fpr, cutoff, tpr, fpr)
    return best[1], best[2], best[3]


def minimum_cutoff(pairs: list[tuple[float, int]], max_lost: float) -> float:
    """The highest cutoff that hides at most `max_lost` of the books graded >= 2."""
    relevant = sorted(score for score, grade in pairs if grade >= 2)
    if not relevant:
        return float("nan")
    allowed = int(max_lost * len(relevant))  # books graded >= 2 that may fall below
    # Any cutoff in (relevant[allowed - 1], relevant[allowed]] loses exactly `allowed`.
    return relevant[allowed]


def _candidates(pairs: list[tuple[float, int]]) -> list[float]:
    scores = sorted({score for score, _ in pairs})
    return [scores[0]] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1e-6]


def split(pairs: list[tuple[float, int]], bands: list[float]) -> dict[int, dict[str, int]]:
    from search.ranking.relevance import level

    table: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for score, grade in pairs:
        table[grade][level(score, tuple(bands))] += 1
    return {grade: dict(row) for grade, row in sorted(table.items())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assessment", type=Path,
                        default=ROOT / "eval" / "reranker" / "assessment.json")
    parser.add_argument("--depth", type=int, default=60,
                        help="shortlist size reranked per query (max 100)")
    parser.add_argument("--max-lost", type=float, default=0.05,
                        help="share of books graded >= 2 the minimum cutoff may hide")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "artifacts" / "relevance_calibration.json")
    args = parser.parse_args()

    judged, reviewed, unreviewed = load_judgements(args.assessment)
    if not judged:
        raise SystemExit(f"no graded judgements in {args.assessment}")
    if unreviewed:
        print(f"warning: {unreviewed} of {reviewed + unreviewed} grades are not human "
              "reviewed; treat the fitted bands as provisional.", file=sys.stderr)

    pairs, backend, missing = collect_scores(judged, min(args.depth, 100))
    if not pairs:
        raise SystemExit("no judged book was in any reranked shortlist")

    minimum = minimum_cutoff(pairs, args.max_lost)
    medium, med_tpr, med_fpr = youden(pairs, 2)
    high, high_tpr, high_fpr = youden(pairs, 3)
    # The bands must ascend; a degenerate fit (e.g. no grade-3 books) falls back upward.
    current = settings.relevance_bands.get(backend, [0.1, 0.3, 0.65])
    fitted = [minimum, medium, high]
    fitted = [current[i] if value != value else value for i, value in enumerate(fitted)]
    fitted[1] = max(fitted[1], fitted[0])
    fitted[2] = max(fitted[2], fitted[1])
    fitted = [round(value, 3) for value in fitted]

    by_grade: dict[int, list[float]] = defaultdict(list)
    for score, grade in pairs:
        by_grade[grade].append(score)

    print(f"\nbackend: {backend}   judged pairs scored: {len(pairs)}   "
          f"not in shortlist: {missing}\n")
    print("grade   n     min     p10     median  p90     max")
    for grade in sorted(by_grade):
        values = sorted(by_grade[grade])
        deciles = statistics.quantiles(values, n=10) if len(values) > 1 else values * 9
        print(f"{grade:>5} {len(values):>4}  {values[0]:.3f}   {deciles[0]:.3f}   "
              f"{statistics.median(values):.3f}   {deciles[-1]:.3f}   {values[-1]:.3f}")

    print(f"\nfitted bands [minimum, medium, high]: {fitted}   (current: {current})")
    print(f"  medium: grade>=2 kept {med_tpr:.0%}, grade<=1 let through {med_fpr:.0%}")
    print(f"  high:   grade 3 kept {high_tpr:.0%}, grade<=2 let through {high_fpr:.0%}")
    print("\nhow the fitted bands label the judged books:")
    for grade, row in split(pairs, fitted).items():
        print(f"  grade {grade}: " + ", ".join(f"{k} {v}" for k, v in sorted(row.items())))

    merged = {**settings.relevance_bands, backend: fitted}
    print("\napply with this line in .env:")
    print("BOOKSEARCH_RELEVANCE_BANDS=" + json.dumps(merged, separators=(",", ":")))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "assessment": str(args.assessment), "backend": backend,
        "reviewed_grades": reviewed, "unreviewed_grades": unreviewed,
        "pairs": len(pairs), "not_in_shortlist": missing, "max_lost": args.max_lost,
        "fitted": fitted, "current": current,
        "by_grade": {grade: sorted(values) for grade, values in by_grade.items()},
        "split": split(pairs, fitted),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
