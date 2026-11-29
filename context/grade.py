"""Marks the personal answers against data/answer-key.json, without reading any note's text.

Reminder questions: the answer must name every expected reminder (or date), and
a yes/no question must say yes. Note questions: search must have found the
expected note (by title), and the answer must not be "I can't find that".

    .venv/bin/python context/grade.py results/context-answers-<model>-<mode>.json ...
"""

import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = json.loads((ROOT / "data/answer-key.json").read_text())["answers"]


def date_forms(iso: str) -> list[str]:
    d = date.fromisoformat(iso)
    return [iso, f"{d:%B} {d.day}", f"{d:%b} {d.day}", f"{d:%b}. {d.day}", f"{d.month}/{d.day}"]


def grade(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    marks = []
    for i, r in enumerate(data["results"], start=1):
        key = KEY[str(i)]
        answer = r["answer"].lower()
        if key["kind"] == "reminders":
            wanted = [t.lower() for t in key.get("titles", [])]
            dates = key.get("dates", [])
            hits = sum(1 for t in wanted if t in answer) + sum(1 for d in dates if any(f.lower() in answer for f in date_forms(d)))
            total = len(wanted) + len(dates)
            if key.get("yes"):
                hits, total = int(bool(re.search(r"\byes\b|have finished|completed|done", answer))), 1
            score = hits / total if total else 0
            marks.append({"q": i, "kind": "reminders", "score": round(score, 2)})
        else:
            found = any(key["title"].lower() in s.lower() for s in r["sources"])
            answered = "can't find" not in answer and "cannot find" not in answer
            marks.append({"q": i, "kind": "note", "found": found, "answered": answered, "score": 1.0 if found and answered else 0.5 if found else 0.0})
    reminder = [m["score"] for m in marks if m["kind"] == "reminders"]
    note = [m for m in marks if m["kind"] == "note"]
    times = sorted(r["total_s"] for r in data["results"])
    return {
        "file": Path(path).name,
        "reminder questions (avg score of 15)": round(sum(reminder) / len(reminder), 2),
        "reminder questions fully right": sum(1 for s in reminder if s == 1),
        "note questions: right note found": sum(1 for m in note if m["found"]),
        "note questions: found and answered": sum(1 for m in note if m["found"] and m["answered"]),
        "median seconds": times[len(times) // 2],
        "marks": marks,
    }


if __name__ == "__main__":
    for path in sys.argv[1:]:
        g = grade(path)
        print({k: v for k, v in g.items() if k != "marks"})
        print("   ", " ".join(f"{m['q']}:{m['score']}" for m in g["marks"]))
