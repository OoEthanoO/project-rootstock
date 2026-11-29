"""Replays the YanReminders event log into the current reminders, on this Mac.

Writes data/reminders.jsonl: one reminder per line with its title, notes, due
date, whether it is open, completed (and when), hidden or high priority.
Nothing leaves the machine.

    .venv/bin/python ingest/reminders.py
"""

import json
from datetime import datetime
from pathlib import Path

STATE = Path.home() / "Library/Containers/com.ethanyanxu.yanreminders/Data/Library/Application Support/YanReminders/state.json"
OUT = Path(__file__).resolve().parent.parent / "data" / "reminders.jsonl"


def when(ms):
    return datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M") if ms else None


def main() -> None:
    events = sorted(json.loads(STATE.read_text())["events"], key=lambda e: e.get("at", 0))
    reminders: dict[str, dict] = {}
    for e in events:
        rid, kind = e.get("reminder"), e["type"]
        if kind == "created":
            reminders[rid] = {"title": e.get("title", ""), "notes": e.get("notes", ""), "due": e.get("due") or None,
                              "created": when(e.get("at")), "completed": None, "hidden": False, "high": False, "deleted": False}
            continue
        r = reminders.get(rid)
        if r is None:
            continue
        if kind == "edited":
            for key in ("title", "notes", "due"):
                if key in e:
                    r[key] = e[key] or None if key == "due" else e[key]
        elif kind == "completed":
            r["completed"] = when(e.get("at"))
        elif kind == "uncompleted":
            r["completed"] = None
        elif kind == "deleted":
            r["deleted"] = True
        elif kind in ("hidden", "unhidden"):
            r["hidden"] = kind == "hidden"
        elif kind == "prioritySet":
            r["high"] = bool(e.get("high"))
    kept = [r for r in reminders.values() if not r["deleted"]]
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for r in kept:
            r.pop("deleted")
            r["status"] = "completed" if r["completed"] else "open"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    open_count = sum(1 for r in kept if r["status"] == "open")
    print(f"{len(kept)} reminders ({open_count} open) -> {OUT}")


if __name__ == "__main__":
    main()
