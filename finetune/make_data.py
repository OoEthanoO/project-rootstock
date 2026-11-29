"""Milestone 4 training data: new general questions, answered by Claude, never the test questions.

    .venv/bin/python finetune/make_data.py questions   # about 400 new questions over 16 subjects
    .venv/bin/python finetune/make_data.py answers     # Claude's answers, in parallel
    .venv/bin/python finetune/make_data.py split       # train.jsonl / valid.jsonl for mlx_lm lora
    .venv/bin/python finetune/make_data.py answers-short   # second try: Claude's SHORT answers
    .venv/bin/python finetune/make_data.py split-short     # -> finetune/data-short/

The first fine-tune imitated Claude's long answers and got worse (the small
model copied the length and the derivations but not the knowledge). The second
trains on answers of at most about 80 words: the habit to teach a small model is
"say less, be right".

Contamination guard: every new question is embedded and dropped if it is too
close (cosine 0.85 or more) to any of the 25 general test questions, which are
only ever used for grading.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
from backends import CLOUD_MODEL, GENERAL_INSTRUCTION, load_env  # noqa: E402

OUT = ROOT / "finetune/data"
SUBJECTS = [
    "high-school physics (mechanics, rotation, energy)", "thermodynamics and gases", "chemistry (acids, bases, equilibrium)",
    "calculus (derivatives, integrals, related rates)", "algebra and functions", "probability and combinatorics",
    "algorithms and data structures", "computer networking", "computer security and cryptography",
    "machine learning concepts", "GPU and computer architecture", "Python programming (short functions)",
    "regular expressions and text processing", "English literature (themes, characters)", "study skills and interviews",
    "estimation and Fermi problems",
]


def client():
    load_env()
    import anthropic
    return anthropic.Anthropic()


def ask(c, prompt: str, effort: str = "low") -> str:
    r = c.beta.messages.create(
        model=CLOUD_MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": effort}, messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in r.content if b.type == "text").strip()


def test_questions() -> list[str]:
    text = (ROOT / "requests/draft.md").read_text().split("## General (G)")[1]
    return [re.sub(r"^\d+\.\s*", "", l).strip() for l in text.splitlines() if re.match(r"^\d+\.", l)]


def questions() -> None:
    c = client()
    found = []
    with ThreadPoolExecutor(8) as pool:
        lists = pool.map(lambda s: ask(c, (
            f"Write 25 different questions a curious Grade 12 student might ask an AI assistant about {s}. "
            "Mix short factual questions with ones that need an explanation, a worked example, or a short piece of code. "
            "One question per line, no numbering, nothing else."), "medium"), SUBJECTS)
        for subject, text in zip(SUBJECTS, lists):
            for line in text.splitlines():
                q = re.sub(r"^[\-\d.)\s]+", "", line).strip()
                if len(q) > 12:
                    found.append({"subject": subject, "question": q})
    # Contamination guard against the 25 test questions.
    sys.path.insert(0, str(ROOT / "context"))
    import mlx.core as mx
    from mlx_embeddings import load as load_embedder
    model, tok = load_embedder("mlx-community/bge-small-en-v1.5-bf16")

    def embed(texts):
        enc = tok.batch_encode_plus(texts, return_tensors="mlx", padding=True, truncation=True, max_length=128)
        e = model(enc["input_ids"], attention_mask=enc["attention_mask"]).text_embeds
        return e / mx.linalg.norm(e, axis=1, keepdims=True)

    tests = embed(test_questions())
    new = embed([f["question"] for f in found])
    closest = mx.max(new @ tests.T, axis=1).tolist()
    kept = [dict(f, closest_test=round(s, 3)) for f, s in zip(found, closest) if s < 0.85]
    dropped = [f["question"] for f, s in zip(found, closest) if s >= 0.85]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "questions.json").write_text(json.dumps({"kept": kept, "dropped_as_too_close_to_test": dropped}, indent=2))
    print(f"{len(found)} questions, {len(kept)} kept, {len(dropped)} dropped as too close to a test question")
    for d in dropped:
        print("  dropped:", d)


def answers() -> None:
    c = client()
    data = json.loads((OUT / "questions.json").read_text())
    done = {}
    path = OUT / "answers.json"
    if path.exists():
        done = {a["question"]: a for a in json.loads(path.read_text())}
    todo = [q for q in data["kept"] if q["question"] not in done]

    def one(q):
        return dict(q, answer=ask(c, f"{GENERAL_INSTRUCTION}\n\n{q['question']}"))

    with ThreadPoolExecutor(8) as pool:
        for i, a in enumerate(pool.map(one, todo), 1):
            done[a["question"]] = a
            if i % 25 == 0:
                path.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False))
                print(f"{i}/{len(todo)}", flush=True)
    path.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False))
    print(f"{len(done)} answers")


SHORT_INSTRUCTION = (
    "Answer in at most 80 words. Give the key fact, idea or result directly and correctly. "
    "No derivations, checks or caveats unless the question asks for them; for code, the shortest correct version."
)


def answers_short() -> None:
    c = client()
    data = json.loads((OUT / "questions.json").read_text())
    path = OUT / "answers-short.json"
    done = {a["question"]: a for a in json.loads(path.read_text())} if path.exists() else {}
    todo = [q for q in data["kept"] if q["question"] not in done]
    with ThreadPoolExecutor(8) as pool:
        for a in pool.map(lambda q: dict(q, answer=ask(c, f"{SHORT_INSTRUCTION}\n\n{q['question']}")), todo):
            done[a["question"]] = a
    path.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False))
    print(f"{len(done)} short answers")


def split(source: str = "answers.json", folder: Path = OUT) -> None:
    import random
    items = [a for a in json.loads((OUT / source).read_text()) if a["answer"] and a["answer"] != "[declined]"]
    folder.mkdir(parents=True, exist_ok=True)
    random.Random(0).shuffle(items)
    n_valid = max(20, len(items) // 10)
    for name, part in (("valid", items[:n_valid]), ("train", items[n_valid:])):
        with (folder / f"{name}.jsonl").open("w") as f:
            for a in part:
                f.write(json.dumps({"messages": [
                    {"role": "user", "content": f"{GENERAL_INSTRUCTION}\n\n{a['question']}"},
                    {"role": "assistant", "content": a["answer"]},
                ]}, ensure_ascii=False) + "\n")
    print(f"train {len(items) - n_valid}, valid {n_valid}")


if __name__ == "__main__":
    {"questions": questions, "answers": answers, "split": split, "answers-short": answers_short,
     "split-short": lambda: split("answers-short.json", ROOT / "finetune/data-short")}[sys.argv[1]]()
