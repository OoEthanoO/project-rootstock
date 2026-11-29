"""Confidence routing: keep a general answer on the Mac when the local model was sure of it.

    .venv/bin/python router/confidence.py calib     # 100 new questions: 3B answers + confidence
    .venv/bin/python router/confidence.py test      # the 25 general test questions: same
    .venv/bin/python router/confidence.py judge     # Claude grades the calibration answers, blind
    .venv/bin/python router/confidence.py analyze   # pick a signal and threshold on calib, apply to test, chart

The threshold is chosen on the calibration questions only (new questions from
milestone 4, none of them near a test question) and then applied unchanged to
the 25 test questions, so the test score is an honest one. General questions
only: personal requests never leave the Mac, whatever the confidence.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
OUT_CALIB = ROOT / "results/confidence-calib.json"
OUT_TEST = ROOT / "results/confidence-test.json"
QUALITY = ROOT / "results/general-quality.json"


def answer_with_confidence(local, request: str) -> dict:
    """The 3B's answer (greedy, as everywhere else) and how sure it was of each token."""
    import mlx.core as mx
    from mlx_lm import stream_generate
    from backends import GENERAL_INSTRUCTION
    chat = local.tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{GENERAL_INSTRUCTION}\n\n{request}"}], add_generation_prompt=True)
    text, chosen, entropies = "", [], []
    for r in stream_generate(local.model, local.tokenizer, chat, max_tokens=400):
        text += r.text
        lp = r.logprobs
        chosen.append(float(lp[r.token]))
        p = mx.exp(lp)
        entropies.append(float(-(p * lp).sum()))
    n = max(len(chosen), 1)
    return {
        "text": text.strip(),
        "tokens": len(chosen),
        "mean_logprob": sum(chosen) / n,
        "min_logprob": min(chosen) if chosen else 0.0,
        "share_below_half": sum(1 for c in chosen if c < math.log(0.5)) / n,
        "mean_entropy": sum(entropies) / n,
    }


def calibration_questions(k: int = 100) -> list[str]:
    data = json.loads((ROOT / "finetune/data/questions.json").read_text())["kept"]
    # Leave out anything resembling a test question, even below the 0.85 contamination line.
    pool = [q["question"] for q in data if q["closest_test"] < 0.75]
    random.Random(7).shuffle(pool)
    return pool[:k]


def test_questions() -> list[str]:
    text = (ROOT / "requests/draft.md").read_text().split("## General (G)")[1]
    return [re.sub(r"^\d+\.\s*", "", l).strip() for l in text.splitlines() if re.match(r"^\d+\.", l)]


def run(questions: list[str], out: Path) -> None:
    from backends import LocalModel
    local = LocalModel()
    done = json.loads(out.read_text()) if out.exists() else {}
    for i, q in enumerate(questions, 1):
        if q in done:
            continue
        done[q] = answer_with_confidence(local, q)
        if i % 10 == 0:
            out.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f"{i}/{len(questions)}", flush=True)
    out.write_text(json.dumps(done, indent=1, ensure_ascii=False))


def judge() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from backends import CLOUD_MODEL, load_env
    from quality import JUDGE_PROMPT
    load_env()
    import anthropic
    client = anthropic.Anthropic()
    data = json.loads(OUT_CALIB.read_text())
    todo = [q for q, a in data.items() if "grade" not in a]

    def grade(q):
        r = client.beta.messages.create(
            model=CLOUD_MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(request=q, answer=data[q]["text"])}],
        )
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return q, int(text[0]) if text[:1].isdigit() else None

    with ThreadPoolExecutor(8) as pool:
        for q, score in pool.map(grade, todo):
            data[q]["grade"] = score
    OUT_CALIB.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    scores = [a["grade"] for a in data.values() if a.get("grade")]
    print(f"graded {len(scores)}: mean {sum(scores) / len(scores):.2f}, good {sum(s >= 4 for s in scores)}")


SIGNALS = {  # higher value = more confident
    "mean_logprob": lambda a: a["mean_logprob"],
    "min_logprob": lambda a: a["min_logprob"],
    "share_below_half": lambda a: -a["share_below_half"],
    "mean_entropy": lambda a: -a["mean_entropy"],
}


def auroc(scores: list[float], good: list[bool]) -> float:
    """How well a signal separates good answers from bad: 0.5 is chance, 1.0 perfect."""
    pos = [s for s, g in zip(scores, good) if g]
    neg = [s for s, g in zip(scores, good) if not g]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def analyze() -> None:
    calib = json.loads(OUT_CALIB.read_text())
    calib = {q: a for q, a in calib.items() if a.get("grade")}
    good = [a["grade"] >= 4 for a in calib.values()]
    report = {"calibration_questions": len(calib), "calibration_good": sum(good), "signals": {}}
    for name, f in SIGNALS.items():
        report["signals"][name] = round(auroc([f(a) for a in calib.values()], good), 3)
    best = max(report["signals"], key=lambda n: report["signals"][n])
    signal = SIGNALS[best]
    # Threshold on calib: the most confident cut that keeps the kept answers' good-rate at 80%+.
    ranked = sorted(calib.values(), key=signal, reverse=True)
    threshold, kept_good = None, 0
    for i, a in enumerate(ranked, 1):
        kept_good += a["grade"] >= 4
        if kept_good / i >= 0.8:
            threshold = signal(a)
    report.update({"signal": best, "threshold": threshold})

    quality = json.loads(QUALITY.read_text())
    test = json.loads(OUT_TEST.read_text())
    rows = []
    for q in test_questions():
        a = test[q]
        same = a["text"] == quality["answers"][q]["local-3B"]["text"]
        rows.append({
            "question": q,
            "confidence": signal(a),
            "local": quality["grades"][q]["local-3B"]["score"],
            "cloud": quality["grades"][q]["cloud"]["score"],
            "same_text_as_graded": same,
        })
    report["test_answers_identical_to_graded"] = sum(r["same_text_as_graded"] for r in rows)

    def outcome(cut):
        kept = [r for r in rows if r["confidence"] >= cut]
        grades = [r["local"] if r["confidence"] >= cut else r["cloud"] for r in rows]
        return {"on_device": len(kept), "mean_grade": round(sum(grades) / len(grades), 2),
                "good": sum(g >= 4 for g in grades)}

    report["test_at_threshold"] = outcome(threshold) if threshold is not None else None
    cuts = sorted({r["confidence"] for r in rows}) + [float("inf")]
    report["curve"] = [dict(outcome(c), cut=c) for c in cuts]
    (ROOT / "results/confidence-analysis.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "curve"}, indent=1))
    chart(report)


def chart(report: dict) -> None:
    """Mean grade against general requests kept on the Mac (of 25), as the threshold moves."""
    w, h, pad = 640, 400, 56
    pts = sorted({(p["on_device"], p["mean_grade"]) for p in report["curve"]})
    x = lambda v: pad + (w - 2 * pad) * v / 25  # noqa: E731
    y = lambda v: h - pad - (h - 2 * pad) * (v - 3) / 2  # noqa: E731  (grades 3 to 5)
    line = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in pts)
    rule = (18, 4.04)  # milestone 3's word-rule router: 18 of 25 general kept local, mean 4.04
    pick = report["test_at_threshold"]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="-apple-system,Helvetica" font-size="12">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#999"/>',
           f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" stroke="#999"/>']
    for g in (3, 3.5, 4, 4.5, 5):
        svg.append(f'<text x="{pad - 8}" y="{y(g) + 4:.1f}" text-anchor="end" fill="#555">{g}</text>')
        svg.append(f'<line x1="{pad}" y1="{y(g):.1f}" x2="{w - pad}" y2="{y(g):.1f}" stroke="#eee"/>')
    for n in range(0, 26, 5):
        svg.append(f'<text x="{x(n):.1f}" y="{h - pad + 18}" text-anchor="middle" fill="#555">{n}</text>')
    svg += [f'<polyline points="{line}" fill="none" stroke="#2563eb" stroke-width="2"/>',
            f'<circle cx="{x(rule[0]):.1f}" cy="{y(rule[1]):.1f}" r="5" fill="#f97316"/>',
            f'<text x="{x(rule[0]) + 8:.1f}" y="{y(rule[1]) - 8:.1f}" fill="#c2410c">word rules (milestone 3)</text>']
    if pick:
        svg += [f'<circle cx="{x(pick["on_device"]):.1f}" cy="{y(pick["mean_grade"]):.1f}" r="5" fill="#2563eb"/>',
                f'<text x="{x(pick["on_device"]) + 8:.1f}" y="{y(pick["mean_grade"]) + 16:.1f}" fill="#1d4ed8">confidence threshold (chosen on calibration)</text>']
    svg += [f'<text x="{w / 2}" y="{h - 14}" text-anchor="middle" fill="#333">general requests answered on the Mac (of 25)</text>',
            f'<text x="16" y="{h / 2}" text-anchor="middle" fill="#333" transform="rotate(-90 16 {h / 2})">mean grade (1-5)</text>',
            f'<text x="{w / 2}" y="28" text-anchor="middle" font-size="14" fill="#111">Quality vs share kept on the Mac (test questions)</text>',
            "</svg>"]
    (ROOT / "results/confidence-curve.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "calib":
        run(calibration_questions(), OUT_CALIB)
    elif step == "test":
        run(test_questions(), OUT_TEST)
    elif step == "judge":
        judge()
    elif step == "analyze":
        analyze()
