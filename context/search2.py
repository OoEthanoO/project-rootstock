"""The personal context layer, version 2 (milestone 2b).

- Hybrid search: BM25 keywords plus local embeddings (bge-small on the GPU),
  merged by reciprocal rank fusion.
- Recency: newer notes and reminders count for more.
- Saved AI chats: notes that look like pasted assistant answers are marked and
  pushed down, so they do not pass for Ethan's own notes.
Everything runs and stays on this Mac; embeddings are cached in data/.
"""

import hashlib
import math
import re
from datetime import date

import mlx.core as mx
from mlx_embeddings import load as load_embedder

from search import BM25, DATA, Passage, load_passages

EMBEDDER = "mlx-community/bge-small-en-v1.5-bf16"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE = DATA / "embeddings.safetensors"

AI_CHAT_MARKERS = [
    r"\bcertainly\b", r"\bsure[!,]", r"\bhere(?:'s| is) (?:a|an|the|your)\b", r"\bi'll\b", r"\blet me\b",
    r"\bas an ai\b", r"\bin summary\b", r"\bkey (?:points|takeaways)\b", r"\*\*[^*]+\*\*", r"^#{1,4} ", r"[📚✅🚀💡🔍📝]",
]


def looks_like_ai_chat(text: str) -> bool:
    hits = sum(1 for marker in AI_CHAT_MARKERS if re.search(marker, text, re.IGNORECASE | re.MULTILINE))
    return hits >= 3


def age_days(when: str, today: date) -> float:
    try:
        return max(0.0, (today - date.fromisoformat(when[:10])).days)
    except ValueError:
        return 365.0


class HybridSearch:
    def __init__(self, passages: list[Passage] | None = None):
        self.passages = passages or load_passages()
        self.bm25 = BM25(self.passages)
        self.model, self.tokenizer = load_embedder(EMBEDDER)
        self.vectors = self._passage_vectors()
        self.ai_chat = [p.source == "note" and looks_like_ai_chat(p.text) for p in self.passages]

    def _embed(self, texts: list[str]) -> mx.array:
        batches = []
        for start in range(0, len(texts), 64):
            enc = self.tokenizer.batch_encode_plus(texts[start:start + 64], return_tensors="mlx", padding=True,
                                                   truncation=True, max_length=256)
            out = self.model(enc["input_ids"], attention_mask=enc["attention_mask"]).text_embeds
            batches.append(out / mx.linalg.norm(out, axis=1, keepdims=True))
        return mx.concatenate(batches)

    def _passage_vectors(self) -> mx.array:
        texts = [f"{p.title}\n{p.text}" for p in self.passages]
        key = hashlib.sha256(("\n\0".join(texts) + EMBEDDER).encode()).hexdigest()
        if CACHE.exists():
            cached = mx.load(str(CACHE))
            if "key" in cached and bytes(memoryview(cached["key"])).decode() == key:
                return cached["vectors"]
        vectors = self._embed(texts)
        mx.save_safetensors(str(CACHE), {"vectors": vectors, "key": mx.array(list(key.encode()), dtype=mx.uint8)})
        return vectors

    def search(self, query: str, k: int = 5, pool: int = 50) -> list[tuple[float, Passage]]:
        today = date.today()
        keyword_ranked = [self.passages.index(p) for _, p in self.bm25.search(query, pool)]
        q = self._embed([QUERY_PREFIX + query])[0]
        similarity = self.vectors @ q
        meaning_ranked = mx.argsort(-similarity)[:pool].tolist()
        fused: dict[int, float] = {}
        for ranking in (keyword_ranked, meaning_ranked):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        scored = []
        for i, score in fused.items():
            p = self.passages[i]
            recency = 0.5 + 0.5 * math.exp(-age_days(p.when, today) / 365)
            chat = 0.4 if self.ai_chat[i] else 1.0
            scored.append((score * recency * chat, i))
        scored.sort(reverse=True)
        return [(s, self.passages[i]) for s, i in scored[:k]]

    def label(self, passage: Passage) -> str:
        """A note's kind as the model is shown it."""
        i = self.passages.index(passage)
        return "saved AI chat, not the user's own writing" if self.ai_chat[i] else passage.source
