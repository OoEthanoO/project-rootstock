"""The router: decides, per request, which backend answers, and says why.

Rules, in order (version 1, deliberately simple and readable):
1. Personal: the request is about the user's own data. Any of: the reminders
   tool fires; it names one of the user's reminders; it speaks in the first
   person; or it matches the user's notes and reminders closely (embedding
   similarity at least 0.70). It stays on the Mac: local_context.
   Personal data is never sent to the cloud, whatever else is true.
2. Hard general: writing code, derivations, comparisons, multi-part
   explanations, practice sets. These go to the cloud when it is available.
3. Everything else general: the local model.
When in doubt, stay on the Mac: a hard request that is fairly close to the
user's data (similarity 0.65 to 0.70) is answered locally, never in the cloud.

The share of requests that never leave the Mac is the project's headline number.
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "context"))
import reminders_tool  # noqa: E402

# First person, but not "give me / tell me / show me", which general requests use too.
PERSONAL = re.compile(r"\b(my|mine|i|i'm|i've)\b|(?<!give )(?<!tell )(?<!show )\bme\b", re.IGNORECASE)
HARD = re.compile(
    r"\b(write (?:a|me)|function|regex|derive|derivation|prove|complexity|compare|explain how|"
    r"practice questions|step by step|estimate|summari[sz]e the (?:main )?themes)\b",
    re.IGNORECASE,
)
PERSONAL_SIMILARITY = 0.70   # matches the user's own data this closely: personal
DOUBT_SIMILARITY = 0.65      # this close: never sent to the cloud, just in case
GENERIC_TITLES = {"rest", "workout", "school", "team", "models", "current list", "new note"}


@dataclass
class Decision:
    backend: str
    reason: str
    similarity: float = 0.0


class Router:
    """Decides per request, using the user's own data (reminder titles and an embedding index)."""

    def __init__(self, index):
        self.index = index  # search2.HybridSearch
        self.titles = {p.title.lower() for p in index.passages if p.source == "reminder"} - GENERIC_TITLES

    def similarity(self, request: str) -> float:
        import mlx.core as mx
        from search2 import QUERY_PREFIX
        q = self.index._embed([QUERY_PREFIX + request])[0]
        return float(mx.max(self.index.vectors @ q))

    def decide(self, request: str, cloud_ok: bool) -> Decision:
        sim = self.similarity(request)
        text = request.lower()
        if reminders_tool.query(request) is not None:
            return Decision("local_context", "personal: asks about reminders by date, priority or status", sim)
        title = next((t for t in self.titles if len(t) >= 3 and re.search(r"\b" + re.escape(t) + r"\b", text)), None)
        if title:
            return Decision("local_context", f"personal: names your reminder '{title}'", sim)
        if PERSONAL.search(request):
            return Decision("local_context", "personal: first person", sim)
        if sim >= PERSONAL_SIMILARITY:
            return Decision("local_context", f"personal: matches your own data ({sim:.2f})", sim)
        if HARD.search(request):
            if sim >= DOUBT_SIMILARITY:
                return Decision("local", f"hard, but close to your data ({sim:.2f}): kept on the Mac to be safe", sim)
            if cloud_ok:
                return Decision("cloud", f"hard general: '{HARD.search(request).group(0)}'", sim)
            return Decision("local", "hard general, but no cloud available", sim)
        return Decision("local", "simple general", sim)
