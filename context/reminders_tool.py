"""A structured query over reminders, for questions about time and status.

Keyword search can't answer "what's due in the next three days?": the answer
depends on dates, not words. This reads the request for a time window or a
status and filters data/reminders.jsonl directly. Returns None when the request
asks for neither, so the caller falls back to search alone.
"""

import json
import re
from datetime import date, timedelta

from search import DATA

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "ten": 10, "fourteen": 14}


def window(request: str, today: date) -> tuple[date, date, str] | None:
    text = request.lower().replace("-", " ")
    m = re.search(r"next (\d+|\w+) days?", text)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUMBERS.get(m.group(1))
        if n:
            return today, today + timedelta(days=n), f"due in the next {n} days"
    if "yesterday" in text:
        return today - timedelta(days=1), today - timedelta(days=1), "from yesterday"
    if "before christmas" in text:
        return today, date(today.year, 12, 24), "due before Christmas"
    for number, name in enumerate(MONTHS, start=1):
        if re.search(rf"\bin {name}\b", text):
            year = today.year if number >= today.month else today.year + 1
            last = (date(year + (number == 12), number % 12 + 1, 1) - timedelta(days=1))
            return date(year, number, 1), last, f"due in {name.capitalize()} {year}"
    if "tomorrow" in text:
        return today + timedelta(days=1), today + timedelta(days=1), "due tomorrow"
    if re.search(r"\btoday\b|\btonight\b", text):
        return today, today, "due today"
    if "this week" in text:
        end = today + timedelta(days=6 - today.weekday())
        return today - timedelta(days=today.weekday()), end, "due this week (Monday to Sunday)"
    if "next week" in text:
        start = today + timedelta(days=7 - today.weekday())
        return start, start + timedelta(days=6), "due next week"
    return None


def query(request: str, today: date | None = None) -> str | None:
    today = today or date.today()
    text = request.lower().replace("-", " ")
    span = window(request, today)
    wants_high = "high priority" in text or "important" in text
    # "Which YanLearn tasks are still open?": open reminders whose titles share a word with the request.
    named = [w for w in re.findall(r"[a-z0-9]+", text) if len(w) > 3 and w not in {"which", "tasks", "still", "open", "what", "have", "reminders", "marked", "priority", "high", "when", "left", "remaining"}]
    named = [w[:-1] if w.endswith("s") else w for w in named]  # "interviews" matches "interview"
    wants_named_open = bool(named) and bool(re.search(r"still open|still have|left to do|remaining", text))
    wants_done = bool(re.search(r"\b(worked on|did i (?:do|finish|complete)|completed|finished)\b", text))
    if not span and not wants_high and not wants_done and not wants_named_open:
        return None
    reminders = [json.loads(line) for line in filter(None, (DATA / "reminders.jsonl").read_text().split("\n"))]

    if wants_done:
        # Completed reminders in the window, or in the last 7 days when no window is named.
        start, end = (span[0], span[1]) if span else (today - timedelta(days=7), today)
        rows = [(r["completed"], f"- {r['title']} (completed {r['completed'][:10]})") for r in reminders
                if r["completed"] and start <= date.fromisoformat(r["completed"][:10]) <= end]
        header = f"From the reminders list, reminders completed {start} to {end}"
    else:
        rows = []
        for r in reminders:
            if r["completed"] or (wants_high and not r["high"]):
                continue
            if wants_named_open and not any(w in r["title"].lower() for w in named):
                continue
            due = date.fromisoformat(r["due"][:10]) if r["due"] else None
            note = " [high priority]" if r["high"] else ""
            if span:
                if due is None or due > span[1]:
                    continue
                if due < span[0]:
                    if span[0] != today:
                        continue
                    note += " [overdue]"  # still open from before the window starts today
            rows.append((str(due or "9999"), f"- {r['title']}" + (f" (due {due})" if due else " (no due date)") + note))
        header = "From the reminders list, open reminders" + (f" {span[2]}" if span else "") + (", high priority" if wants_high else "")
    if not rows:
        return header + ": none."
    # Earliest first, so a cut at 25 drops the furthest dates, never the nearest.
    ordered = [line for _, line in sorted(rows)]
    shown = ordered[:25]
    more = f"\n(and {len(ordered) - 25} more)" if len(ordered) > 25 else ""
    return header + f" ({len(ordered)} in all):\n" + "\n".join(shown) + more
