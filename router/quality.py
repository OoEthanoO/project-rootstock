"""How good is each backend on the GENERAL requests? (Personal requests are never sent here.)

    .venv/bin/python router/quality.py answer   # local and Apple answers to all 25 general requests (no cloud)
    .venv/bin/python router/quality.py cloud    # Claude's answers to the same 25 (needs the key)
    .venv/bin/python router/quality.py answer-ft  # the fine-tuned 3B (milestone 4) on the same 25
    .venv/bin/python router/quality.py judge    # Claude grades every answer 1-5, blind to which backend wrote it

The judge sees only the general request and one answer at a time, with no
backend name. This shows which general requests a local model could have kept
on the Mac without losing quality: the router's next rules come from here.
"""

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
OUT = ROOT / "results/general-quality.json"

JUDGE_PROMPT = """Grade one answer to a request, on a 1-5 scale for correctness and usefulness.
5: correct and complete, a good answer. 4: correct, small gaps. 3: partly correct or notably incomplete.
2: mostly wrong or unhelpful. 1: wrong, or not an answer.

Request: {request}

Answer:
{answer}

Reply with the score as a single digit on the first line, then one short sentence on why."""


def general_requests() -> list[str]:
    text = (ROOT / "requests/draft.md").read_text().split("## General (G)")[1]
    return [re.sub(r"^\d+\.\s*", "", l).strip() for l in text.splitlines() if re.match(r"^\d+\.", l)]


def load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {"answers": {}, "grades": {}}


def save(data: dict) -> None:
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def main() -> None:
    step = sys.argv[1]
    data = load()
    requests = general_requests()
    if step in ("answer", "answer-ft"):
        from backends import ADAPTER, Apple, Local, LocalModel
        if step == "answer-ft":  # milestone 4: a fine-tuned 3B, graded on the same held-out questions
            # Optional: an adapter folder and a name, e.g. answer-ft finetune/adapters-180 local-3B-ft180
            adapter = ROOT / sys.argv[2] if len(sys.argv) > 2 else ADAPTER
            name = sys.argv[3] if len(sys.argv) > 3 else "local-3B-ft"
            backends = {name: Local(LocalModel(adapter=adapter))}
        else:
            backends = {"local-3B": Local(LocalModel()), "apple": Apple()}
        for name, backend in backends.items():
            for r in requests:
                a = backend.answer(r)
                data["answers"].setdefault(r, {})[name] = {"text": a.text, "seconds": round(a.seconds, 2)}
                print(f"{name:8s} {a.seconds:5.1f}s {r[:60]}", flush=True)
            save(data)
    elif step == "cloud":
        from backends import Cloud
        cloud = Cloud()
        for r in requests:
            a = cloud.answer(r)
            data["answers"].setdefault(r, {})["cloud"] = {"text": a.text, "seconds": round(a.seconds, 2)}
            print(f"cloud    {a.seconds:5.1f}s {r[:60]}", flush=True)
        save(data)
    elif step == "judge":
        from backends import CLOUD_MODEL, load_env
        load_env()
        import anthropic
        client = anthropic.Anthropic()
        jobs = [(r, name) for r in requests for name in data["answers"].get(r, {})
                if name not in data["grades"].get(r, {})]  # grade only what hasn't been graded
        random.Random(0).shuffle(jobs)  # mixes backends so the judge never sees them grouped
        for r, name in jobs:
            response = client.beta.messages.create(
                model=CLOUD_MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(request=r, answer=data["answers"][r][name]["text"])}],
            )
            text = "".join(b.text for b in response.content if b.type == "text").strip()
            score = int(text[0]) if text[:1].isdigit() else None
            data["grades"].setdefault(r, {})[name] = {"score": score, "why": text.split("\n", 1)[-1].strip()}
            print(f"{name:8s} {score} {r[:60]}", flush=True)
        save(data)
        names = sorted({n for g in data["grades"].values() for n in g})
        for n in names:
            scores = [g[n]["score"] for g in data["grades"].values() if n in g and g[n]["score"]]
            good = sum(1 for s in scores if s >= 4)
            print(f"{n:8s} mean {sum(scores) / len(scores):.2f}  scored 4+: {good}/{len(scores)}")


if __name__ == "__main__":
    main()
