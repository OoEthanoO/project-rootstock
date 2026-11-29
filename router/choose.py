"""Choosing, per general request, between the two on-device models: the 3B and Apple's.

Milestone 3 found they fail on different questions (at least one was good on 18
of 25), so a good chooser could raise on-device quality without the cloud.

    .venv/bin/python router/choose.py apple     # Apple's model answers the 100 calibration questions
    .venv/bin/python router/choose.py judge     # Claude grades them, blind
    .venv/bin/python router/choose.py analyze   # compare choosers on calibration (leave-one-out), test the best once

Choosers compared (higher-is-3B scores; ties go to the 3B, which is faster):
- always-3B, always-Apple: the baselines.
- neighbours: which model did better on the k calibration questions most similar
  to this one (bge embeddings of the question).
- confidence: the 3B's answer when its least-sure token is above a threshold, else Apple's.
- neighbours+confidence: neighbours, but the 3B's own confidence breaks ties.
The method and its settings are picked on calibration only, then applied once to
the 25 test questions, whose grades for both models come from milestone 3.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
CALIB = ROOT / "results/confidence-calib.json"       # 3B answers, confidence and grades (milestone 5a)
APPLE = ROOT / "results/choose-apple-calib.json"     # Apple's answers and grades
TEST = ROOT / "results/confidence-test.json"
QUALITY = ROOT / "results/general-quality.json"


def apple() -> None:
    from backends import Apple
    model = Apple()
    data = json.loads(APPLE.read_text()) if APPLE.exists() else {}
    for i, q in enumerate(json.loads(CALIB.read_text()), 1):
        if q not in data:
            a = model.answer(q)
            data[q] = {"text": a.text, "seconds": round(a.seconds, 2)}
        if i % 20 == 0:
            APPLE.write_text(json.dumps(data, indent=1, ensure_ascii=False))
            print(f"{i}/100", flush=True)
    APPLE.write_text(json.dumps(data, indent=1, ensure_ascii=False))


def judge() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from backends import CLOUD_MODEL, load_env
    from quality import JUDGE_PROMPT
    load_env()
    import anthropic
    client = anthropic.Anthropic()
    data = json.loads(APPLE.read_text())

    def grade(q):
        r = client.beta.messages.create(
            model=CLOUD_MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(request=q, answer=data[q]["text"])}],
        )
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return q, int(text[0]) if text[:1].isdigit() else None

    with ThreadPoolExecutor(8) as pool:
        for q, score in pool.map(grade, [q for q, a in data.items() if "grade" not in a]):
            data[q]["grade"] = score
    APPLE.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    s = [a["grade"] for a in data.values() if a.get("grade")]
    print(f"Apple on calibration: mean {sum(s) / len(s):.2f}, good {sum(x >= 4 for x in s)}/{len(s)}")


def embed(texts: list[str]):
    import mlx.core as mx
    from mlx_embeddings import load
    model, tok = load("mlx-community/bge-small-en-v1.5-bf16")
    enc = tok.batch_encode_plus(texts, return_tensors="mlx", padding=True, truncation=True, max_length=128)
    e = model(enc["input_ids"], attention_mask=enc["attention_mask"]).text_embeds
    return e / mx.linalg.norm(e, axis=1, keepdims=True)


def analyze() -> None:
    from confidence import test_questions
    c3 = json.loads(CALIB.read_text())
    ca = json.loads(APPLE.read_text())
    qs = [q for q in c3 if c3[q].get("grade") and ca.get(q, {}).get("grade")]
    g3 = {q: c3[q]["grade"] for q in qs}
    ga = {q: ca[q]["grade"] for q in qs}
    conf = {q: c3[q]["min_logprob"] for q in qs}

    tests = test_questions()
    quality = json.loads(QUALITY.read_text())
    tconf = {q: a["min_logprob"] for q, a in json.loads(TEST.read_text()).items()}
    t3 = {q: quality["grades"][q]["local-3B"]["score"] for q in tests}
    ta = {q: quality["grades"][q]["apple"]["score"] for q in tests}

    vectors = embed(qs + tests)
    cv, tv = vectors[: len(qs)], vectors[len(qs):]
    sim_cc = (cv @ cv.T).tolist()
    sim_tc = (tv @ cv.T).tolist()

    def neighbour_vote(sims: list[float], k: int, exclude: int | None = None) -> float:
        order = sorted((i for i in range(len(qs)) if i != exclude), key=lambda i: -sims[i])[:k]
        return sum((g3[qs[i]] - ga[qs[i]]) * sims[i] for i in order)  # > 0 favours the 3B

    def score(picks: dict, a: dict, b: dict) -> dict:
        grades = [a[q] if picks[q] == "3B" else b[q] for q in picks]
        return {"mean": round(sum(grades) / len(grades), 3), "good": sum(x >= 4 for x in grades),
                "3B_share": round(sum(p == "3B" for p in picks.values()) / len(picks), 2)}

    # --- calibration, leave-one-out: each question chosen without its own grades
    candidates = {}
    candidates["always 3B"] = (lambda q, i, vote_fn: "3B", {})
    candidates["always Apple"] = (lambda q, i, vote_fn: "Apple", {})
    for k in (3, 5, 9, 15):
        candidates[f"neighbours k={k}"] = (lambda q, i, vote_fn, k=k: "3B" if vote_fn(i, k) >= 0 else "Apple", {"k": k})
    for t in (-2.5, -2.0, -1.5, -1.2, -0.8):
        candidates[f"confidence >= {t}"] = (lambda q, i, vote_fn, t=t: "3B" if conf_of(q) >= t else "Apple", {"t": t})
    for k in (5, 9):
        for t in (-2.0, -1.5):
            candidates[f"neighbours k={k} + confidence {t}"] = (
                lambda q, i, vote_fn, k=k, t=t: "3B" if (vote_fn(i, k) > 0 or (vote_fn(i, k) == 0 and conf_of(q) >= t)) else "Apple",
                {"k": k, "t": t})

    conf_of = conf.get
    calib_results = {}
    for name, (choose, _) in candidates.items():
        picks = {q: choose(q, i, lambda i, k: neighbour_vote(sim_cc[i], k, exclude=i)) for i, q in enumerate(qs)}
        calib_results[name] = score(picks, g3, ga)
    oracle = {q: "3B" if g3[q] >= ga[q] else "Apple" for q in qs}
    calib_results["oracle (best of the two, known in hindsight)"] = score(oracle, g3, ga)
    best = max((n for n in calib_results if not n.startswith("oracle")), key=lambda n: calib_results[n]["mean"])

    # --- test, once, with the chosen method
    conf_of = tconf.get
    choose = candidates[best][0]
    test_picks = {q: choose(q, i, lambda i, k: neighbour_vote(sim_tc[i], k)) for i, q in enumerate(tests)}
    test_results = {
        "chosen": score(test_picks, t3, ta),
        "always 3B": score({q: "3B" for q in tests}, t3, ta),
        "always Apple": score({q: "Apple" for q in tests}, t3, ta),
        "oracle": score({q: "3B" if t3[q] >= ta[q] else "Apple" for q in tests}, t3, ta),
    }
    report = {"calibration_questions": len(qs), "calibration": calib_results, "chosen_method": best,
              "test": test_results, "test_picks": test_picks}
    (ROOT / "results/choose-analysis.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "test_picks"}, indent=1))


if __name__ == "__main__":
    {"apple": apple, "judge": judge, "analyze": analyze}[sys.argv[1]]()
