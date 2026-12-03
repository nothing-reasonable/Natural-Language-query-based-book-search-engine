"""Save explicitly chosen assistant judgments; this helper never infers a grade.

`show` displays shuffled catalogue data only. `record` accepts a JSON list of
manual decisions on stdin. Each decision uses the displayed 1-based item index,
a grade 0-3 (or "U"), a reason, and selected catalogue evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import reranker_evaluation as ev

FOLDER = Path(__file__).resolve().parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("show", "detail", "record", "summary"))
    parser.add_argument("query", nargs="?")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--description", type=int, default=700)
    parser.add_argument("--bio", type=int, default=0)
    parser.add_argument("--items", type=int, nargs="+")
    parser.add_argument("--find", nargs="+")
    args = parser.parse_args()
    path = FOLDER / "assessment.json"
    sheet = ev.read_json(path)
    if args.command == "summary":
        for row in sheet["queries"]:
            statuses = {}
            for item in row["books"]:
                key = item["judgment"]["status"]
                statuses[key] = statuses.get(key, 0) + 1
            print(row["id"], len(row["books"]), statuses)
        return
    row = next(r for r in sheet["queries"] if r["id"] == args.query)
    if args.command in {"show", "detail"}:
        print(row["id"], row["query"], "\nINTENT:", row["intent"], "\nGUIDANCE:", row["guidance"])
        for index, item in enumerate(row["books"], 1):
            if args.items and index not in args.items:
                continue
            if not args.items and not args.start <= index < args.start + args.limit:
                continue
            meta = item["metadata"]
            print(f"\n[{index}] {item['book_id']} | {meta.get('title')} | {meta.get('author')}")
            for field, limit in (("description", args.description), ("author_bio", args.bio)):
                if not limit and args.command != "detail":
                    continue
                value = str(meta.get(field) or "")
                if args.find:
                    spans = []
                    for term in args.find:
                        start = 0
                        while (position := value.find(term, start)) >= 0:
                            spans.append((max(0, position - 100), min(len(value), position + len(term) + 140)))
                            start = position + len(term)
                    merged = []
                    for left, right in sorted(spans):
                        if merged and left <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
                        else:
                            merged.append((left, right))
                    text = " | ".join(value[left:right] for left, right in merged)
                    print(f"{field} ({len(value)} chars), matching passages: {text or '[none]'}")
                    continue
                text = value if args.command == "detail" else value[:limit]
                print(f"{field} ({len(value)} chars): {text}")
            if args.command == "detail":
                print("publish_year:", meta.get("publish_year"))
        return
    decisions = json.loads(sys.stdin.read())
    indices = set()
    for decision in decisions:
        index, grade = decision[0], decision[1]
        if index in indices:
            raise ValueError("repeated index in manual decisions")
        indices.add(index)
        item = row["books"][index - 1]
        if item["judgment"].get("human_reviewed"):
            raise ValueError("do not overwrite human-reviewed judgments")
        if not decision[2].strip():
            raise ValueError("a manual reason is required")
        evidence = []
        for selected in decision[3:]:
            if isinstance(selected, str):
                selected = {"field": selected, "quote": str(item["metadata"].get(selected) or "")}
            field, quote = selected["field"], selected["quote"]
            if field not in ev.METADATA_FIELDS or not quote.strip():
                raise ValueError("invalid/empty evidence")
            if quote not in str(item["metadata"].get(field) or ""):
                raise ValueError(f"quote absent from {args.query}/{index}/{field}")
            evidence.append(selected)
        if grade != "U" and (type(grade) is not int or grade not in range(4) or not evidence):
            raise ValueError("grade 0-3 and exact evidence, or U, are required")
        item["judgment"] = {
            "status": "unjudgeable" if grade == "U" else "graded",
            "grade": None if grade == "U" else grade, "reason": decision[2], "evidence": evidence,
            "assessor": "Codex", "assessor_type": "assistant", "human_reviewed": False, "reviewer": "",
        }
    bundle, protocol = ev.read_run_protocol(FOLDER / "run.json")
    ev.check_assessment(bundle, protocol, sheet)
    ev.write_json(path, sheet)
    with (FOLDER / "manual_decisions.jsonl").open("a", encoding="utf-8") as journal:
        journal.write(json.dumps({"query_id": args.query, "decisions": decisions}, ensure_ascii=False) + "\n")
    print(f"Saved {len(decisions)} manual assistant drafts for {args.query}; human review remains false.")


if __name__ == "__main__":
    main()
