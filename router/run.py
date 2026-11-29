"""Milestone 3: every request through the router, logged with backend, reason and timing.

    .venv/bin/python router/run.py

Writes results/router-run.json (git-ignored: it holds personal answers) and
results/router-summary.json (counts and timings only, safe to commit).
Without a cloud key, hard general requests are answered locally and marked so.
"""

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
sys.path.insert(0, str(ROOT / "context"))

from backends import Apple, Cloud, Local, LocalContext, LocalModel, cloud_available  # noqa: E402
from route import Router  # noqa: E402


def requests() -> list[tuple[str, str]]:
    text = (ROOT / "requests/draft.md").read_text()
    personal = text.split("## Personal context (P)")[1].split("## General (G)")[0]
    general = text.split("## General (G)")[1]
    pick = lambda block: [re.sub(r"^\d+\.\s*", "", l).strip() for l in block.splitlines() if re.match(r"^\d+\.", l)]  # noqa: E731
    return [("personal", r) for r in pick(personal)] + [("general", r) for r in pick(general)]


def main() -> None:
    cloud_ok = cloud_available()
    local_model = LocalModel()
    context = LocalContext(local_model)
    backends = {"local_context": context, "local": Local(local_model), "apple": Apple()}
    if cloud_ok:
        backends["cloud"] = Cloud()
    router = Router(context.index)

    log = []
    for kind, request in requests():
        t0 = time.perf_counter()
        decision = router.decide(request, cloud_ok)
        decide_ms = (time.perf_counter() - t0) * 1000
        answer = backends[decision.backend].answer(request)
        # The rule that matters most, checked on every request: personal never leaves the Mac.
        assert not (kind == "personal" and answer.left_device), f"personal request sent off the Mac: {request}"
        log.append({"kind": kind, "request": request, "backend": decision.backend, "reason": decision.reason,
                    "similarity": round(decision.similarity, 3), "decide_ms": round(decide_ms, 1),
                    "seconds": round(answer.seconds, 2), "left_device": answer.left_device, "answer": answer.text})
        print(f"{len(log):2d} {decision.backend:13s} {answer.seconds:5.1f}s  {request[:60]}", flush=True)

    (ROOT / "results/router-run.json").write_text(json.dumps({"cloud": cloud_ok, "runs": log}, indent=2, ensure_ascii=False))
    on_device = sum(1 for r in log if not r["left_device"])
    by_backend = {}
    for r in log:
        b = by_backend.setdefault(r["backend"], {"count": 0, "seconds": []})
        b["count"] += 1
        b["seconds"].append(r["seconds"])
    summary = {
        "requests": len(log),
        "cloud_available": cloud_ok,
        "on_device": on_device,
        "on_device_share": round(on_device / len(log), 3),
        "personal_sent_off_device": sum(1 for r in log if r["kind"] == "personal" and r["left_device"]),
        "backends": {k: {"count": v["count"], "median_s": sorted(v["seconds"])[len(v["seconds"]) // 2]} for k, v in by_backend.items()},
        "median_decide_ms": sorted(r["decide_ms"] for r in log)[len(log) // 2],
    }
    (ROOT / "results/router-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
