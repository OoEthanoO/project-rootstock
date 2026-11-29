"""Milestone 2: answers the personal requests on this Mac with search + a local model.

For each personal request in requests/draft.md: find the top passages in your
notes and reminders, give them and today's date to the local model, and save
the answer with the titles of the passages it was shown. The passages
themselves stay in data/ (not committed); results/context-answers.json holds
only requests, answers, source titles and timings.

    .venv/bin/python context/answer.py [model] [v1|v2]

v1: keyword search (BM25) only. v2: the reminders tool for time and status
questions, plus hybrid search (keywords + local embeddings, recency, saved AI
chats marked).
"""

import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import BM25, load_passages  # noqa: E402
import reminders_tool  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen2.5-3B-Instruct-4bit"
MODE = sys.argv[2] if len(sys.argv) > 2 else "v1"
TOP_K = 5


def personal_requests() -> list[str]:
    text = (ROOT / "requests/draft.md").read_text()
    section = text.split("## Personal context (P)")[1].split("## General (G)")[0]
    return [re.sub(r"^\d+\.\s*", "", line).strip() for line in section.splitlines() if re.match(r"^\d+\.", line)]


def prompt_for(request: str, passages, tool_result: str | None = None, label=lambda p: p.source) -> str:
    blocks = [f"[{i + 1}] ({label(p)}, {p.when}) {p.title}\n{p.text}" for i, (_, p) in enumerate(passages)]
    if tool_result:
        blocks.insert(0, f"[reminders list]\n{tool_result}")
    context = "\n\n".join(blocks)
    return (
        f"Today is {date.today():%A, %B %d, %Y}. You answer questions about the user's own notes and reminders.\n"
        "Use ONLY the passages below. If they do not contain the answer, say \"I can't find that in your notes.\"\n"
        "A [reminders list] block, when there is one, is exact and complete: answer from it first and name every item in it.\n"
        "Otherwise answer in at most three sentences.\n\n"
        f"{context}\n\nQuestion: {request}"
    )


def main() -> None:
    if MODE == "v2":
        from search2 import HybridSearch
        index = HybridSearch()
        label = index.label
    else:
        index = BM25(load_passages())
        label = lambda p: p.source  # noqa: E731
    model, tokenizer = load(MODEL)
    results = []
    for request in personal_requests():
        t0 = time.perf_counter()
        found = index.search(request, TOP_K)
        tool_result = reminders_tool.query(request) if MODE == "v2" else None
        search_ms = (time.perf_counter() - t0) * 1000
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt_for(request, found, tool_result, label)}], add_generation_prompt=True)
        start = time.perf_counter()
        answer, first, last = "", None, None
        for response in stream_generate(model, tokenizer, chat, max_tokens=200):
            if first is None:
                first = time.perf_counter() - start
            answer += response.text
            last = response
        results.append({
            "request": request,
            "answer": answer.strip(),
            "sources": ([f"tool: {tool_result.splitlines()[0]}"] if tool_result else []) + [f"{p.source}: {p.title}" for _, p in found],
            "search_ms": round(search_ms, 1),
            "prompt_tokens": last.prompt_tokens,
            "time_to_first_token_s": round(first, 2),
            "total_s": round(time.perf_counter() - t0, 2),
        })
        print(f"{len(results):2d}. {request[:60]} -> {round(time.perf_counter() - t0, 1)} s", flush=True)
    name = MODEL.split("/")[1]
    out = ROOT / "results" / f"context-answers-{name}-{MODE}.json"
    out.write_text(json.dumps({"model": MODEL, "mode": MODE, "date": f"{date.today()}", "top_k": TOP_K, "results": results}, indent=2, ensure_ascii=False))
    print(f"-> {out}")
    del model
    mx.clear_cache()


if __name__ == "__main__":
    main()
