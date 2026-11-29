"""Verifiers: decide by looking at the answers, not the question (milestone 5, part 3).

Part 2 found that the better of the 3B and Apple's model can't be predicted from the
question. Here both models answer, and three cheap local checks look at what they wrote:

- judge:      the 3B reads the request and both answers and says which is better
              (asked in both orders, P("A") averaged, to cancel position bias).
- agreement:  cosine similarity of the two answers (bge embeddings). If two different
              models say the same thing, it is more likely right.
- self_check: the 3B's P("Yes") that its own answer is correct.

    .venv/bin/python router/verify.py run       # signals for the 100 calibration and 25 test questions
    .venv/bin/python router/verify.py analyze   # choose 3B vs Apple; route Mac vs cloud; thresholds on calib only

Everything runs on the Mac; no API calls (the grades already exist from parts 1 and 2).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
CALIB3 = ROOT / "results/confidence-calib.json"
CALIBA = ROOT / "results/choose-apple-calib.json"
TEST = ROOT / "results/confidence-test.json"
QUALITY = ROOT / "results/general-quality.json"
OUT = ROOT / "results/verify-signals.json"

JUDGE = """Two AI assistants answered the same request. Decide which answer is more correct and useful.

Request: {request}

Answer A:
{a}

Answer B:
{b}

Which answer is better? Reply with a single letter: A or B."""

SELF = """Request: {request}

Proposed answer:
{a}

Is the proposed answer correct and complete? Reply with a single word: Yes or No."""


def rows() -> dict:
    """{split: {question: {"3B": text, "Apple": text, "g3": grade, "ga": grade, "gc": cloud grade or None, "conf": min_logprob}}}"""
    from confidence import test_questions
    c3, ca = json.loads(CALIB3.read_text()), json.loads(CALIBA.read_text())
    calib = {q: {"3B": c3[q]["text"], "Apple": ca[q]["text"], "g3": c3[q]["grade"], "ga": ca[q]["grade"],
                 "gc": None, "conf": c3[q]["min_logprob"]}
             for q in c3 if c3[q].get("grade") and ca.get(q, {}).get("grade")}
    quality, tconf = json.loads(QUALITY.read_text()), json.loads(TEST.read_text())
    test = {q: {"3B": quality["answers"][q]["local-3B"]["text"], "Apple": quality["answers"][q]["apple"]["text"],
                "g3": quality["grades"][q]["local-3B"]["score"], "ga": quality["grades"][q]["apple"]["score"],
                "gc": quality["grades"][q]["cloud"]["score"], "conf": tconf[q]["min_logprob"]}
            for q in test_questions()}
    return {"calib": calib, "test": test}


def run() -> None:
    import time
    import mlx.core as mx
    from backends import LocalModel
    from choose import embed
    local = LocalModel()
    tok = local.tokenizer

    def first_token_probs(prompt: str, options: list[str]) -> list[float]:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
        logits = local.model(mx.array([ids]))[0, -1]
        lp = logits - mx.logsumexp(logits)
        opt = [tok.encode(o, add_special_tokens=False)[0] for o in options]
        p = [float(mx.exp(lp[i])) for i in opt]
        return [x / sum(p) for x in p]

    data = rows()
    out = {}
    for split, items in data.items():
        qs = list(items)
        e3, ea = embed([items[q]["3B"] for q in qs]), embed([items[q]["Apple"] for q in qs])
        agree = (e3 * ea).sum(axis=1).tolist()
        out[split] = {}
        t0 = time.perf_counter()
        for q, ag in zip(qs, agree):
            r = items[q]
            ab = first_token_probs(JUDGE.format(request=q, a=r["3B"], b=r["Apple"]), ["A", "B"])[0]
            ba = first_token_probs(JUDGE.format(request=q, a=r["Apple"], b=r["3B"]), ["A", "B"])[1]
            yes = first_token_probs(SELF.format(request=q, a=r["3B"]), ["Yes", "No"])[0]
            out[split][q] = dict(r, judge=(ab + ba) / 2, judge_ab=ab, judge_ba=ba, agreement=ag, self_check=yes)
        print(f"{split}: {len(qs)} questions, {(time.perf_counter() - t0) / len(qs):.2f} s each", flush=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))


def auroc(scores, good):
    pos = [s for s, g in zip(scores, good) if g]
    neg = [s for s, g in zip(scores, good) if not g]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def mean(xs):
    return round(sum(xs) / len(xs), 2)


def analyze() -> None:
    data = json.loads(OUT.read_text())
    cal, test = data["calib"], data["test"]
    report = {}

    # --- 1. Choosing 3B vs Apple with the judge. Threshold on calibration.
    def choose_outcome(items, cut):
        g = [r["g3"] if r["judge"] >= cut else r["ga"] for r in items.values()]
        return {"mean": mean(g), "good": sum(x >= 4 for x in g),
                "3B_share": round(sum(r["judge"] >= cut for r in items.values()) / len(items), 2)}

    cuts = sorted({r["judge"] for r in cal.values()}) + [1.01]
    best_cut = max(cuts, key=lambda c: (choose_outcome(cal, c)["mean"], -abs(c - 0.5)))
    decided = [r for r in cal.values() if r["g3"] != r["ga"]]
    report["judge"] = {
        "position_bias_mean_P(A)": round(sum((r["judge_ab"] + 1 - r["judge_ba"]) / 2 for r in cal.values()) / len(cal), 3),
        "calib_accuracy_where_grades_differ": round(sum((r["judge"] >= 0.5) == (r["g3"] > r["ga"]) for r in decided) / len(decided), 3),
        "calib_questions_where_grades_differ": len(decided),
        "auroc_3B_better": round(auroc([r["judge"] for r in decided], [r["g3"] > r["ga"] for r in decided]), 3),
        "cut_chosen_on_calib": best_cut,
        "calib": {"judge at 0.5": choose_outcome(cal, 0.5), "judge at chosen cut": choose_outcome(cal, best_cut)},
        "test": {"judge at 0.5": choose_outcome(test, 0.5), "judge at chosen cut": choose_outcome(test, best_cut),
                 "always 3B": choose_outcome(test, -1), "always Apple": choose_outcome(test, 2),
                 "oracle": {"mean": mean([max(r["g3"], r["ga"]) for r in test.values()]),
                            "good": sum(max(r["g3"], r["ga"]) >= 4 for r in test.values())}},
    }

    # --- 2. Mac vs cloud: is the answer we'd keep good? Signals compared by AUROC on calibration.
    signals = {
        "min_logprob (part 1)": lambda r: r["conf"],
        "agreement": lambda r: r["agreement"],
        "self_check": lambda r: r["self_check"],
        "judge (3B preferred)": lambda r: r["judge"],
    }
    # Combined: rank-average of confidence and agreement, ranks taken within calibration.
    def ranker(key):
        vals = sorted(key(r) for r in cal.values())
        return lambda r: sum(v <= key(r) for v in vals) / len(vals)
    rc, ra = ranker(signals["min_logprob (part 1)"]), ranker(signals["agreement"])
    signals["confidence + agreement"] = lambda r: (rc(r) + ra(r)) / 2

    good3 = [r["g3"] >= 4 for r in cal.values()]
    report["mac_vs_cloud"] = {"calib_auroc_3B_answer_good": {
        n: round(auroc([f(r) for r in cal.values()], good3), 3) for n, f in signals.items()}}

    def route(items, f, cut):
        g = [r["g3"] if f(r) >= cut else r["gc"] for r in items.values()]
        return {"on_device": sum(f(r) >= cut for r in items.values()), "mean": mean(g), "good": sum(x >= 4 for x in g)}

    results = {}
    for n, f in signals.items():
        # Same rule as part 1: the loosest cut whose kept calibration answers are still 80% good.
        ranked = sorted(cal.values(), key=f, reverse=True)
        cut, kept = None, 0
        for i, r in enumerate(ranked, 1):
            kept += r["g3"] >= 4
            if kept / i >= 0.8:
                cut = f(r)
        results[n] = {"cut": cut, "calib_kept": sum(f(r) >= cut for r in cal.values()), "test": route(test, f, cut)}
    report["mac_vs_cloud"]["test_at_80pct_cut"] = results
    report["mac_vs_cloud"]["test_reference"] = {
        "all on Mac (3B)": route(test, lambda r: 1, 0), "all to cloud": route(test, lambda r: 0, 1)}
    (ROOT / "results/verify-analysis.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()
