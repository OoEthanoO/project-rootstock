"""Milestone 8: newer small local models on milestone 7's 191 fresh questions.

    .venv/bin/python router/models.py answer     # each candidate answers all 191 (downloads it on first use)
    .venv/bin/python router/models.py judge      # Claude grades every answer blind, same prompt as before
    .venv/bin/python router/models.py analyze    # quality, speed and memory against the Qwen2.5 3B

Same instruction and token cap as the 3B everywhere else (GENERAL_INSTRUCTION, 400 tokens), greedy. Models
with a "thinking" mode answer with it off, so every model answers directly, as the 3B does.
"""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
import freshtest  # noqa: E402

OUT = ROOT / "results/models-answers.json"   # {model: {question: {"text", "seconds", "tokens"}}}
OUT_GRADES = ROOT / "results/models-grades.json"
OUT_ANALYSIS = ROOT / "results/models-analysis.json"

BASELINE = "mlx-community/Qwen2.5-3B-Instruct-4bit"
CANDIDATES = [
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "mlx-community/Qwen3.5-4B-4bit",
    "mlx-community/gemma-4-e4b-it-4bit",
    "mlx-community/Qwen3.5-9B-4bit",
    "mlx-community/Qwen2.5-7B-Instruct-4bit",  # already on the Mac since milestone 1
]


def load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def answer_all() -> None:
    import mlx.core as mx
    from mlx_lm import load as load_model, stream_generate
    from backends import GENERAL_INSTRUCTION
    done = load()
    questions = freshtest.fresh()
    for name in CANDIDATES:
        got = done.setdefault(name, {})
        if len(got) >= len(questions):
            continue
        t_load = time.perf_counter()
        model, tok = load_model(name)
        print(f"{name}: loaded in {time.perf_counter() - t_load:.0f} s", flush=True)
        mx.reset_peak_memory()
        for i, q in enumerate(questions, 1):
            if q in got:
                continue
            messages = [{"role": "user", "content": f"{GENERAL_INSTRUCTION}\n\n{q}"}]
            try:
                chat = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                chat = tok.apply_chat_template(messages, add_generation_prompt=True)
            t0, text, n, first = time.perf_counter(), "", 0, None
            for r in stream_generate(model, tok, chat, max_tokens=400):
                if first is None:
                    first = time.perf_counter() - t0
                text += r.text
                n += 1
            got[q] = {"text": text.strip(), "seconds": round(time.perf_counter() - t0, 2),
                      "first_token_s": round(first or 0, 3), "tokens": n}
            if i % 20 == 0:
                OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))
                print(f"  {i}/{len(questions)}", flush=True)
        done["_peak_memory_gb"] = dict(done.get("_peak_memory_gb", {}), **{name: round(mx.get_peak_memory() / 1e9, 2)})
        OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))
        del model, tok
        mx.clear_cache()


def judge() -> None:
    from quality import JUDGE_PROMPT
    c = freshtest.client()
    answers = load()
    grades = json.loads(OUT_GRADES.read_text()) if OUT_GRADES.exists() else {}
    jobs = [(m, q, a["text"]) for m in CANDIDATES for q, a in answers.get(m, {}).items()
            if q not in grades.get(m, {})]
    random.Random(9).shuffle(jobs)  # models interleaved; the judge never sees which wrote an answer

    def grade(job):
        m, q, text = job
        out = freshtest.ask(c, JUDGE_PROMPT.format(request=q, answer=text))
        return m, q, int(out[0]) if out[:1].isdigit() else None

    with ThreadPoolExecutor(8) as pool:
        for m, q, score in pool.map(grade, jobs):
            grades.setdefault(m, {})[q] = score
    OUT_GRADES.write_text(json.dumps(grades, indent=1))
    for m in CANDIDATES:
        s = [v for v in grades.get(m, {}).values() if v]
        if s:
            print(f"{m}: {len(s)} graded, mean {np.mean(s):.2f}, good {sum(x >= 4 for x in s)}")


def analyze() -> None:
    questions = freshtest.fresh()
    fresh_grades = json.loads(freshtest.OUT_GRADES.read_text())
    local3b = json.loads(freshtest.OUT_LOCAL.read_text())
    answers, grades = load(), json.loads(OUT_GRADES.read_text())
    base = np.array([fresh_grades[q]["local"] for q in questions], float)
    cloud = np.array([fresh_grades[q]["cloud"] for q in questions], float)
    rng = np.random.default_rng(31)
    boots = [rng.integers(0, len(questions), len(questions)) for _ in range(2000)]
    rows = {BASELINE: {"mean": round(float(base.mean()), 2), "good_share": round(float((base >= 4).mean()), 3),
                       "median_tokens": round(float(np.median([local3b[q].get("tokens", 0) for q in questions])), 0), "tokens_per_second_milestone_1": 89}}
    report = {"questions": len(questions), "cloud_mean": round(float(cloud.mean()), 2), "models": {}}
    for m in CANDIDATES:
        g = np.array([grades.get(m, {}).get(q) or 0 for q in questions], float)
        a = answers[m]
        diffs = [float(g[i].mean() - base[i].mean()) for i in boots]
        secs = [a[q]["seconds"] for q in questions]
        toks = [a[q]["tokens"] for q in questions]
        report["models"][m] = {
            "mean": round(float(g.mean()), 2),
            "good_share": round(float((g >= 4).mean()), 3),
            "minus_3b_95ci": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
            "median_seconds": round(float(np.median(secs)), 2),
            "tokens_per_second": round(float(np.sum(toks) / np.sum(secs)), 1),
            "median_first_token_s": round(float(np.median([a[q]["first_token_s"] for q in questions])), 3),
            "hit_token_cap": int(sum(t >= 400 for t in toks)),
            "peak_memory_gb": answers.get("_peak_memory_gb", {}).get(m),
        }
        print(m, report["models"][m], flush=True)
    report["baseline_3b"] = rows[BASELINE]
    OUT_ANALYSIS.write_text(json.dumps(report, indent=1))


def routed() -> None:
    """Each model as the router's local backend: milestone 3's word rules unchanged, cloud for the rest.
    Also every candidate against the smallest one (Qwen3-4B-2507), paired bootstrap."""
    questions = freshtest.fresh()
    fresh_grades = json.loads(freshtest.OUT_GRADES.read_text())
    grades = json.loads(OUT_GRADES.read_text())
    cloud = np.array([fresh_grades[q]["cloud"] for q in questions], float)
    keeps = freshtest.word_rule_keeps(questions)
    local = {BASELINE: np.array([fresh_grades[q]["local"] for q in questions], float)}
    local.update({m: np.array([grades[m].get(q) or 0 for q in questions], float) for m in CANDIDATES})
    rng = np.random.default_rng(37)
    boots = [rng.integers(0, len(questions), len(questions)) for _ in range(2000)]
    ref = local[CANDIDATES[0]]
    report = {"on_device_share": round(float(keeps.mean()), 3), "cloud_mean": round(float(cloud.mean()), 2), "models": {}}
    for m, g in local.items():
        mix = np.where(keeps, g, cloud)
        d = [float(g[i].mean() - ref[i].mean()) for i in boots]
        report["models"][m] = {
            "alone": round(float(g.mean()), 2),
            "word_rules_mean": round(float(mix.mean()), 2),
            "kept_mean": round(float(g[keeps].mean()), 2),
            "vs_qwen3_4b_95ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
        }
        print(m, report["models"][m], flush=True)
    (ROOT / "results/models-routed.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"answer": answer_all, "judge": judge, "analyze": analyze, "routed": routed}[sys.argv[1]]()
