"""Milestone 7: a fresh test set for milestone 6's difficulty models (rules in results/milestone-7-prereg.md).

    .venv/bin/python router/freshtest.py questions   # Claude writes new questions; too-close ones dropped
    .venv/bin/python router/freshtest.py local       # the 3B answers them, with confidence
    .venv/bin/python router/freshtest.py cloud       # Claude answers them (the cloud backend, unchanged)
    .venv/bin/python router/freshtest.py judge       # Claude grades every answer blind, local and cloud shuffled
    .venv/bin/python router/freshtest.py analyze     # milestone 6's models, frozen, on the new questions

Everything is general (nothing personal is ever sent off the Mac); the word-rule decisions below use
the router's own index of the user's data, on the Mac.
"""

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
sys.path.insert(0, str(ROOT / "context"))
import difficulty as d6  # noqa: E402
from confidence import OUT_CALIB, auroc, run, test_questions  # noqa: E402

OUT = ROOT / "results/fresh-test.json"           # {"questions": [...], "dropped": [...]}
OUT_LOCAL = ROOT / "results/fresh-local.json"    # the 3B's answers + confidence, like confidence-calib.json
OUT_CLOUD = ROOT / "results/fresh-cloud.json"    # {question: text}
OUT_GRADES = ROOT / "results/fresh-grades.json"  # {question: {"local": n, "cloud": n}}
OUT_ANALYSIS = ROOT / "results/fresh-analysis.json"

TOPICS = [
    "math (algebra, calculus, probability, contest problems)",
    "physics and chemistry homework",
    "biology, earth science and health",
    "programming, algorithms and debugging",
    "computers, networks, GPUs and how AI models work",
    "English literature, essays and writing",
    "history, economics and current affairs",
    "everyday life: study habits, money, cooking, sport, jobs, travel",
]


def client():
    from backends import load_env
    load_env()
    import anthropic
    return anthropic.Anthropic()


def ask(c, prompt: str, effort: str = "low") -> str:
    from backends import CLOUD_MODEL
    r = c.beta.messages.create(
        model=CLOUD_MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": effort}, messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in r.content if b.type == "text").strip()


def questions(per_topic: int = 32, keep: int = 200) -> None:
    examples = "\n".join(test_questions())
    c = client()
    prompt = (
        "Here are requests a Grade 12 student really typed into an AI assistant:\n\n{ex}\n\n"
        "Write {n} NEW requests of the same kind about {topic}: the same mix of short facts, explanations, "
        "worked problems, estimates and small pieces of code, in the same plain, sometimes terse style, as a "
        "student would type them. Vary difficulty from easy to hard. Do not reuse or rephrase the examples. "
        "One request per line, no numbering, nothing else."
    )
    with ThreadPoolExecutor(8) as pool:
        lists = list(pool.map(lambda t: ask(c, prompt.format(ex=examples, n=per_topic, topic=t), "medium"), TOPICS))
    found = []
    for topic, text in zip(TOPICS, lists):
        for line in text.splitlines():
            q = re.sub(r"^[\-\d.)\s]+", "", line).strip()
            if len(q) > 12:
                found.append({"topic": topic, "question": q})

    # Far from everything seen before: milestone 6's 386 training questions and the 25 old test questions.
    seen = list(json.loads(OUT_CALIB.read_text())) + list(json.loads(d6.OUT_POOL.read_text())) + test_questions()
    vecs = d6.embed([f["question"] for f in found] + seen)
    new, old = vecs[:len(found)], vecs[len(found):]
    closest_old = (new @ old.T).max(1)
    order = list(range(len(found)))
    random.Random(17).shuffle(order)  # spread the kept questions across topics
    kept, dropped = [], []
    for i in order:
        f = dict(found[i], closest_seen=round(float(closest_old[i]), 3))
        too_close_new = any(float(new[i] @ new[j]) >= 0.85 for j in (k["_i"] for k in kept))
        if closest_old[i] >= 0.75 or too_close_new or len(kept) >= keep:
            dropped.append(f["question"])
        else:
            kept.append(dict(f, _i=i))
    for k in kept:
        k.pop("_i")
    OUT.write_text(json.dumps({"questions": kept, "dropped": dropped}, indent=1, ensure_ascii=False))
    print(f"{len(found)} written, {len(kept)} kept, {len(dropped)} dropped")


def fresh() -> list[str]:
    return [q["question"] for q in json.loads(OUT.read_text())["questions"]]


def cloud() -> None:
    from backends import Cloud
    backend = Cloud()
    done = json.loads(OUT_CLOUD.read_text()) if OUT_CLOUD.exists() else {}
    todo = [q for q in fresh() if q not in done]
    with ThreadPoolExecutor(6) as pool:
        for q, a in zip(todo, pool.map(lambda q: backend.answer(q).text, todo)):
            done[q] = a
    OUT_CLOUD.write_text(json.dumps(done, indent=1, ensure_ascii=False))
    print(f"cloud answers: {len(done)}")


def judge() -> None:
    from quality import JUDGE_PROMPT
    c = client()
    local = json.loads(OUT_LOCAL.read_text())
    clouds = json.loads(OUT_CLOUD.read_text())
    grades = json.loads(OUT_GRADES.read_text()) if OUT_GRADES.exists() else {}
    jobs = [(q, src, text) for q in fresh() for src, text in (("local", local[q]["text"]), ("cloud", clouds[q]))
            if src not in grades.get(q, {})]
    random.Random(5).shuffle(jobs)  # local and cloud interleaved; the judge never sees which is which

    def grade(job):
        q, src, text = job
        out = ask(c, JUDGE_PROMPT.format(request=q, answer=text))
        return q, src, int(out[0]) if out[:1].isdigit() else None

    with ThreadPoolExecutor(8) as pool:
        for q, src, score in pool.map(grade, jobs):
            grades.setdefault(q, {})[src] = score
    OUT_GRADES.write_text(json.dumps(grades, indent=1))
    for src in ("local", "cloud"):
        s = [g[src] for g in grades.values() if g.get(src)]
        print(f"{src}: {len(s)} graded, mean {np.mean(s):.2f}, good {sum(x >= 4 for x in s)}")


def word_rule_keeps(qs: list[str]) -> np.ndarray:
    """Milestone 3's router, unchanged: True where it would answer on the Mac."""
    from route import Router
    from search2 import HybridSearch
    router = Router(HybridSearch())
    return np.array([router.decide(q, cloud_ok=True).backend != "cloud" for q in qs])


def analyze() -> None:
    grades = json.loads(OUT_GRADES.read_text())
    qs = [q for q in fresh() if grades.get(q, {}).get("local") and grades[q].get("cloud")]
    local_ans = json.loads(OUT_LOCAL.read_text())
    local = np.array([grades[q]["local"] for q in qs], float)
    cloud = np.array([grades[q]["cloud"] for q in qs], float)
    y_test = local >= 4

    # Milestone 6's training set and features, exactly as there.
    calib = {q: a for q, a in json.loads(OUT_CALIB.read_text()).items() if a.get("grade")}
    pool = {q: a for q, a in json.loads(d6.OUT_POOL.read_text()).items() if a.get("grade")}
    train = {**calib, **pool}
    tq = list(train)
    y = np.array([train[q]["grade"] >= 4 for q in tq], float)
    vecs = d6.embed(tq + qs)
    e_tr, e_te = vecs[:len(tq)], vecs[len(tq):]
    s_tr, s_te = np.array([d6.surface(q) for q in tq]), np.array([d6.surface(q) for q in qs])
    c_tr = np.array([d6.confidence_features(train[q]) for q in tq])
    c_te = np.array([d6.confidence_features(local_ans[q]) for q in qs])
    frozen = json.loads(d6.OUT_ANALYSIS.read_text())["models"]  # milestone 6's chosen regularisation
    sets = {
        "min_logprob only (milestone 5a)": (c_tr[:, :1], c_te[:, :1]),
        "question: embedding + surface": (np.hstack([e_tr, s_tr]), np.hstack([e_te, s_te])),
        "answer: all confidence signals": (c_tr, c_te),
        "both: embedding + surface + confidence": (np.hstack([e_tr, s_tr, c_tr]), np.hstack([e_te, s_te, c_te])),
    }
    scores = {}
    for name, (xtr, xte) in sets.items():
        a, b = d6.standardise(xtr, xte)
        scores[name] = d6.predict(d6.fit(a, y, frozen[name]["l2"]), b)

    rng = np.random.default_rng(23)
    boots = [rng.integers(0, len(qs), len(qs)) for _ in range(1000)]
    base = scores["min_logprob only (milestone 5a)"]
    rules = word_rule_keeps(qs)

    def grade_keeping(s: np.ndarray, k: int) -> float:
        keep = np.zeros(len(qs), bool)
        keep[np.argsort(-s)[:k]] = True
        return round(float(np.where(keep, local, cloud).mean()), 2)

    shares = {"25%": 0.25, "50%": 0.5, f"{rules.mean():.0%} (word rules' share)": float(rules.mean()), "80%": 0.8, "90%": 0.9}
    report = {"questions": len(qs), "local_mean": round(float(local.mean()), 2), "cloud_mean": round(float(cloud.mean()), 2),
              "local_good": int(y_test.sum()),
              "word_rules": {"on_device": int(rules.sum()), "share": round(float(rules.mean()), 2),
                             "mean_grade": round(float(np.where(rules, local, cloud).mean()), 2)},
              "models": {}}
    for name, s in scores.items():
        entry = {"auroc": round(auroc(s.tolist(), y_test.tolist()), 3),
                 "grade_at_share": {lab: grade_keeping(s, round(sh * len(qs))) for lab, sh in shares.items()}}
        if s is not base:
            diffs = [auroc(s[i].tolist(), y_test[i].tolist()) - auroc(base[i].tolist(), y_test[i].tolist()) for i in boots]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            entry["auroc_minus_min_logprob_95ci"] = [round(float(lo), 3), round(float(hi), 3)]
        report["models"][name] = entry
        print(f"{name:42s} AUROC {entry['auroc']:.3f}  {entry.get('auroc_minus_min_logprob_95ci', '')}  {entry['grade_at_share']}")
    five = report["models"]["answer: all confidence signals"]
    lo = five["auroc_minus_min_logprob_95ci"][0]
    report["primary_decision"] = "switch to the five-signal model" if lo > 0 else "keep min_logprob (gain did not hold up)"
    print("word rules:", report["word_rules"])
    print("PRIMARY:", report["primary_decision"])
    OUT_ANALYSIS.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "questions":
        questions()
    elif step == "local":
        run(fresh(), OUT_LOCAL)
    elif step == "cloud":
        cloud()
    elif step == "judge":
        judge()
    elif step == "analyze":
        analyze()
