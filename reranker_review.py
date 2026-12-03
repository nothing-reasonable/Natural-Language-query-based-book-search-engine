"""Build a portable, blinded human-review page from an assessment sheet."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_review(assessment: dict, out: Path) -> None:
    """Export judgments without inferring grades, approving them, or exposing ranks."""
    source = ROOT / "eval" / "review_template.html"
    if out.suffix.lower() != ".html" or out.resolve() == source.resolve():
        raise ValueError("choose an HTML output path separate from the review template")
    template = source.read_text(encoding="utf-8")
    # Catalogue strings can contain HTML, including closing script tags.
    payload = json.dumps(assessment, ensure_ascii=False).replace("&", "\\u0026")
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__ASSESSMENT_JSON__", payload), encoding="utf-8")

    with out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("query_id", "query", "book_id", "title", "author", "status",
                         "grade", "reason", "evidence", "assessor", "human_reviewed", "reviewer"))
        for row in assessment["queries"]:
            for item in row["books"]:
                judgment, metadata = item["judgment"], item["metadata"]
                writer.writerow((row["id"], row["query"], item["book_id"], metadata.get("title"),
                                 metadata.get("author"), judgment["status"], judgment["grade"],
                                 judgment["reason"], json.dumps(judgment["evidence"], ensure_ascii=False),
                                 judgment["assessor"], judgment["human_reviewed"], judgment["reviewer"]))

    counts, grades, rows = Counter(), Counter(), []
    for row in assessment["queries"]:
        statuses = Counter(b["judgment"]["status"] for b in row["books"])
        reviewed = sum(b["judgment"].get("human_reviewed") is True for b in row["books"])
        counts.update(statuses)
        grades.update(str(b["judgment"]["grade"]) for b in row["books"]
                      if b["judgment"]["status"] == "graded")
        rows.append(f"| {row['id']} | {row['query']} | {len(row['books'])} | "
                    f"{statuses['graded']} | {statuses['unjudgeable']} | "
                    f"{statuses['pending']} | {reviewed} |")
    notes = [
        "# Catalogue-supported assessment review", "",
        f"Run digest: {assessment['run_digest']}", "",
        f"{len(assessment['queries'])} queries; {sum(counts.values())} query–book pairs. "
        f"Graded: {counts['graded']}; unjudgeable: {counts['unjudgeable']}; pending: {counts['pending']}.",
        "Grade counts: " + ", ".join(f"{grade}: {grades[grade]}" for grade in ("0", "1", "2", "3")) + ".",
        "",
        "These are draft relevance judgments, not measured search metrics. Graded assistant "
        "judgments need your named review. Unjudgeable means the recorded metadata does not "
        "establish relevance; it is not grade 0. Every numeric grade has exact field evidence.",
        "",
        "Open the HTML file beside this document in a browser. It works offline and shows "
        "shuffled books without ranking scores or system labels. Enter your reviewer name, "
        "read the original metadata and evidence, correct the judgment when needed, and "
        "explicitly confirm each reviewed pair. Edits clear its previous review confirmation.",
        "",
        "Download progress regularly. Load a saved assessment JSON to resume; the page rejects "
        "a different run or altered catalogue evidence. Nothing is sent over the network. "
        "Download assessment_reviewed.json when finished; copying it into the evaluation "
        "directory does not overwrite the original draft.",
        "",
        "From the repository root, validate and score the downloaded assessment:", "",
        "    python reranker_evaluation.py check --assessment eval/reranker/assessment_reviewed.json",
        "    python reranker_evaluation.py score --assessment eval/reranker/assessment_reviewed.json",
        "",
        "Final metrics require every included pair to have a supported numeric judgment and "
        "every assistant grade to be reviewed. Unresolved cases remain blockers. Additional "
        "catalogue evidence requires a traceable updated export and a corresponding pool; do "
        "not edit frozen metadata or invent evidence. A provisional subset report requires "
        "an explicit decision and --allow-partial; it never counts missing evidence as zero.",
        "",
        "| Query | Text | Pairs | Numeric drafts | Unjudgeable | Pending | Human reviewed |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows, "",
        "The CSV beside this document contains every draft grade, reason, and exact excerpt. "
        "Filtering status=unjudgeable identifies missing evidence. Browser review exports JSON, "
        "which is the format consumed by the evaluator.", "",
    ]
    out.with_suffix(".md").write_text("\n".join(notes), encoding="utf-8")
