"""The personal context layer, version 1: keyword search (BM25) over notes and reminders.

Everything is built on this Mac from data/notes.jsonl and data/reminders.jsonl.
Notes are split into passages of about 120 words; each reminder is one passage.
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
WORD = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
STOP = set("the a an and or of to in on at for is are was were be it this that with as by from i my me you your what which when how do does did can".split())


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


@dataclass
class Passage:
    source: str   # "note" or "reminder"
    title: str
    when: str     # note modified date, or reminder due date
    text: str


def load_passages(size: int = 120) -> list[Passage]:
    passages: list[Passage] = []
    # Split on real newlines only: splitlines() also breaks at Unicode line separators inside notes.
    for line in filter(None, (DATA / "notes.jsonl").read_text().split("\n")):
        note = json.loads(line)
        body = note["text"].split()
        for start in range(0, max(len(body), 1), size):
            chunk = " ".join(body[start:start + size])
            passages.append(Passage("note", note["title"], note["modified"][:10], chunk))
    for line in filter(None, (DATA / "reminders.jsonl").read_text().split("\n")):
        r = json.loads(line)
        status = f"completed {r['completed']}" if r["completed"] else "open"
        flags = ", high priority" if r["high"] else ""
        flags += ", hidden" if r["hidden"] else ""
        text = f"Reminder: {r['title']}. Due {r['due'] or 'no due date'}. Status: {status}{flags}. {r['notes']}".strip()
        passages.append(Passage("reminder", r["title"], r["due"] or "", text))
    return passages


class BM25:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.docs = [Counter(words(p.title + " " + p.text)) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        frequency = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 5) -> list[tuple[float, Passage]]:
        terms = words(query)
        scores = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for t in terms:
                if t in doc:
                    tf = doc[t]
                    score += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average))
            if score:
                scores.append((score, i))
        scores.sort(reverse=True)
        return [(s, self.passages[i]) for s, i in scores[:k]]
