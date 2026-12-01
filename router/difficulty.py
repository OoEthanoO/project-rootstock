"""Milestone 6: a learned difficulty signal, to replace the word rules for general requests.

    .venv/bin/python router/difficulty.py answer    # the 3B answers the rest of milestone 4's questions, with confidence
    .venv/bin/python router/difficulty.py judge     # Claude grades those answers, blind (same prompt as milestone 3)
    .venv/bin/python router/difficulty.py analyze   # train on calibration + pool, test on the 25 general test questions

Two kinds of signal, so the question "can we decide before answering?" gets its own answer:

- **Before answering** (question only): the question's embedding (bge-small, on the Mac) and a few
  surface features. If this works, a hard question goes to the cloud without the 3B spending time on it.
- **After answering**: the 3B's own confidence (milestone 5a's min token logprob and friends).
- **Both** together.

Classifiers are L2-regularised logistic regressions in plain numpy (no scikit-learn in the venv). The
regularisation is picked by 5-fold cross-validation on the training questions only; the 25 test
questions are touched once, at the end. Training questions: the 100 graded in milestone 5a plus
the rest of milestone 4's new questions (all far from any test question: cosine < 0.75).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
from confidence import OUT_CALIB, OUT_TEST, QUALITY, auroc, run, test_questions  # noqa: E402

OUT_POOL = ROOT / "results/difficulty-pool.json"
OUT_ANALYSIS = ROOT / "results/difficulty-analysis.json"
EMBEDDER = "mlx-community/bge-small-en-v1.5-bf16"


def pool_questions() -> list[str]:
    """Milestone 4's new questions not already used for calibration, all far from the test set."""
    data = json.loads((ROOT / "finetune/data/questions.json").read_text())["kept"]
    calib = set(json.loads(OUT_CALIB.read_text()))
    return [q["question"] for q in data if q["closest_test"] < 0.75 and q["question"] not in calib]


def judge_pool() -> None:
    """The same blind grading as milestone 5a, on the pool's answers."""
    import confidence
    confidence.OUT_CALIB = OUT_POOL  # judge() grades whatever file this points at
    confidence.judge()


def embed(texts: list[str]) -> np.ndarray:
    import mlx.core as mx
    from mlx_embeddings import load as load_embedder
    model, tokenizer = load_embedder(EMBEDDER)
    out = []
    for start in range(0, len(texts), 64):
        enc = tokenizer.batch_encode_plus(texts[start:start + 64], return_tensors="mlx", padding=True,
                                          truncation=True, max_length=256)
        v = model(enc["input_ids"], attention_mask=enc["attention_mask"]).text_embeds
        out.append(np.array(v / mx.linalg.norm(v, axis=1, keepdims=True)))
    return np.concatenate(out)


HARD_WORDS = re.compile(r"\b(write|code|function|regex|derive|prove|calculate|step by step|estimate|compare|why|how)\b", re.I)


def surface(q: str) -> list[float]:
    return [len(q.split()) / 20, float(bool(re.search(r"\d", q))), float(bool(HARD_WORDS.search(q))),
            float("?" in q)]


def confidence_features(a: dict) -> list[float]:
    return [a["min_logprob"], a["mean_logprob"], a["share_below_half"], a["mean_entropy"], np.log1p(a["tokens"])]


# --- Logistic regression -------------------------------------------------------------------

def standardise(train: np.ndarray, *others: np.ndarray):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return [(m - mu) / sd for m in (train, *others)]


def fit(x: np.ndarray, y: np.ndarray, l2: float, steps: int = 3000, lr: float = 0.1) -> np.ndarray:
    xb = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(xb @ w)))
        grad = xb.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0]
        w -= lr * grad
    return w


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.hstack([x, np.ones((len(x), 1))]) @ w)))


def cv_auroc(x: np.ndarray, y: np.ndarray, l2: float, folds: int = 5, seed: int = 7) -> tuple[float, np.ndarray]:
    """Out-of-fold scores, so the AUROC and the threshold below are honest on the training set."""
    order = np.random.default_rng(seed).permutation(len(y))
    scores = np.zeros(len(y))
    for f in range(folds):
        held = order[f::folds]
        kept = np.setdiff1d(order, held)
        xt, xh = standardise(x[kept], x[held])
        scores[held] = predict(fit(xt, y[kept], l2), xh)
    return auroc(scores.tolist(), y.astype(bool).tolist()), scores


def threshold_for(scores: np.ndarray, y: np.ndarray, good_rate: float) -> float | None:
    """The lowest score whose kept set (everything at or above it) is still good_rate good."""
    order = np.argsort(-scores)
    cut, good = None, 0
    for i, j in enumerate(order, 1):
        good += y[j]
        if good / i >= good_rate:
            cut = scores[j]
    return cut


def analyze() -> None:
    calib = {q: a for q, a in json.loads(OUT_CALIB.read_text()).items() if a.get("grade")}
    pool = {q: a for q, a in json.loads(OUT_POOL.read_text()).items() if a.get("grade")} if OUT_POOL.exists() else {}
    train = {**calib, **pool}
    quality = json.loads(QUALITY.read_text())
    test_answers = json.loads(OUT_TEST.read_text())
    tests = test_questions()

    train_q = list(train)
    y = np.array([train[q]["grade"] >= 4 for q in train_q], dtype=float)
    local = np.array([quality["grades"][q]["local-3B"]["score"] for q in tests])
    cloud = np.array([quality["grades"][q]["cloud"]["score"] for q in tests])
    y_test = (local >= 4).astype(float)

    vecs = embed(train_q + tests)
    e_train, e_test = vecs[:len(train_q)], vecs[len(train_q):]
    s_train = np.array([surface(q) for q in train_q])
    s_test = np.array([surface(q) for q in tests])
    c_train = np.array([confidence_features(train[q]) for q in train_q])
    c_test = np.array([confidence_features(test_answers[q]) for q in tests])

    feature_sets = {
        "min_logprob only (milestone 5a)": (c_train[:, :1], c_test[:, :1]),
        "question: surface words": (s_train, s_test),
        "question: embedding + surface": (np.hstack([e_train, s_train]), np.hstack([e_test, s_test])),
        "answer: all confidence signals": (c_train, c_test),
        "both: embedding + surface + confidence": (np.hstack([e_train, s_train, c_train]),
                                                    np.hstack([e_test, s_test, c_test])),
    }

    def route(scores: np.ndarray, cut: float | None) -> dict:
        keep = scores >= cut if cut is not None else np.zeros(len(scores), bool)
        grades = np.where(keep, local, cloud)
        return {"on_device": int(keep.sum()), "mean_grade": round(float(grades.mean()), 2),
                "good": int((grades >= 4).sum())}

    report = {"train_questions": len(train_q), "train_good": int(y.sum()), "test_questions": len(tests),
              "test_local_good": int(y_test.sum()), "models": {}}
    for name, (xtr, xte) in feature_sets.items():
        best = max(((cv_auroc(xtr, y, l2)[0], l2) for l2 in (0.001, 0.01, 0.1, 1.0)), key=lambda t: t[0])
        cv, l2 = best
        _, oof = cv_auroc(xtr, y, l2)
        a, b = standardise(xtr, xte)
        w = fit(a, y, l2)
        test_scores = predict(w, b)
        entry = {"l2": l2, "cv_auroc": round(cv, 3),
                 "test_auroc": round(auroc(test_scores.tolist(), y_test.astype(bool).tolist()), 3)}
        for rate in (0.7, 0.8):
            # Threshold from out-of-fold training scores, mapped to the final model's scale by rank:
            # the share of training questions kept at that rate.
            cut_oof = threshold_for(oof, y, rate)
            share = float((oof >= cut_oof).mean()) if cut_oof is not None else 0.0
            train_scores = predict(w, a)
            cut = float(np.quantile(train_scores, 1 - share)) if share > 0 else None
            entry[f"test_at_{int(rate * 100)}"] = dict(route(test_scores, cut), train_share_kept=round(share, 2))
        # Same number kept on the Mac for every method: the grade when the k most confident stay local.
        order = np.argsort(-test_scores)
        entry["test_grade_at_k"] = {}
        for k in (5, 10, 15, 18, 20):
            keep = np.zeros(len(tests), bool)
            keep[order[:k]] = True
            entry["test_grade_at_k"][k] = round(float(np.where(keep, local, cloud).mean()), 2)
        entry["_oof"] = oof
        report["models"][name] = entry
        print(f"{name:42s} cv {entry['cv_auroc']:.3f}  test {entry['test_auroc']:.3f}  "
              f"@70 {entry['test_at_70']}  @80 {entry['test_at_80']}", flush=True)
    # Paired bootstrap over the training questions: is a method's out-of-fold AUROC really above min_logprob's?
    base = report["models"]["min_logprob only (milestone 5a)"]["_oof"]
    rng = np.random.default_rng(11)
    for name, entry in report["models"].items():
        oof = entry.pop("_oof")
        if oof is base:
            continue
        diffs = []
        for _ in range(1000):
            idx = rng.integers(0, len(y), len(y))
            yy = y[idx].astype(bool).tolist()
            diffs.append(auroc(oof[idx].tolist(), yy) - auroc(base[idx].tolist(), yy))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        entry["cv_auroc_minus_min_logprob_95ci"] = [round(float(lo), 3), round(float(hi), 3)]
        print(f"{name:42s} vs min_logprob: AUROC diff 95% CI [{lo:+.3f}, {hi:+.3f}]  grade@k {entry['test_grade_at_k']}")
    print("min_logprob grade@k", report["models"]["min_logprob only (milestone 5a)"]["test_grade_at_k"])
    report["models"]["min_logprob only (milestone 5a)"].pop("_oof", None)
    report["reference"] = {"all_local": route(np.ones(len(tests)), 0.5), "all_cloud": route(np.zeros(len(tests)), 0.5),
                           "word_rules_milestone_3": {"on_device": 18, "mean_grade": 4.04, "good": 18}}
    OUT_ANALYSIS.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "answer":
        run(pool_questions(), OUT_POOL)
    elif step == "judge":
        judge_pool()
    elif step == "analyze":
        analyze()
