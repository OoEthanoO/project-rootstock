# Project Rootstock

**How much of what you ask an AI can a single Mac answer itself: privately, with your own data, and well enough?**

Rootstock is a miniature of a bigger pitch (`project.md`): Apple running its own models on its own silicon, with a private personal-context layer, and the rented cloud model made swappable and then retired. The miniature builds those three layers on one MacBook Pro (M2 Pro, 16 GB) and measures them on 50 real requests: 25 that need my own notes and reminders, and 25 general ones.

## Headline results

| | Result |
|---|---|
| **Requests answered on the Mac** | **43 of 50 (86%)** with word-rule routing; a confidence dial moves this between 100% and 50% |
| **Personal requests sent off the Mac** | **0 of 25**, checked on every request (the run stops if one leaves) |
| **Personal questions about my reminders** | score 0.55 → **0.91** once the 3B model calls a local reminders tool instead of guessing from search |
| **General answers, mean grade (of 5)** | 3.40 local 3B only → **4.04 routed** → 4.24 with confidence routing at 76% on the Mac (cloud alone: 4.92) |
| **Speed** | 1.3 s median on the Mac vs 4.7 s in the cloud; 10 ms to decide where a request goes |
| **Newer local model** (milestone 8) | fresh-question grade 3.12 (Qwen2.5 3B) → **3.64** (Qwen3-4B-2507, 2.6 GB); routed 3.61 → **4.02** at the same 78% on the Mac |
| **Hand-written Metal matmul** | **66–81% of MLX's** speed at N = 4096 (80–88% at 2048) after six versions |

The chart that is the project's result, grade against share kept on the Mac as the confidence threshold moves: [`results/confidence-curve.svg`](results/confidence-curve.svg).

## The three layers

### 1. A model built for the hardware

- **Baseline** (milestone 1): Qwen2.5 at 0.5B, 1.5B, 3B and 7B, 4-bit, in MLX. Generation runs at 285, 158, 89 and 43 tokens/s. The 7B reads its weights at about 181 of the M2 Pro's 200 GB/s, so generation is limited by memory bandwidth, not arithmetic. Prefill of 1,500 tokens takes 0.4–4.7 s, so retrieval has to keep prompts short. Peak memory is at most 5.2 GB.
- **Fine-tuning made it worse** (milestone 4a). Three LoRA fine-tunes of the 3B on 400 Claude-written answers all scored below the base on held-out questions (2.28–2.88 against 3.40), while held-out loss fell from 1.83 to 1.31. Lower loss, worse answers: loss was the wrong signal.
- **One kernel by hand** (milestone 4b): a matrix multiply in Metal through `mx.fast.metal_kernel`. Naive 16%, tiled 15%, register-blocked 38%, Apple's simdgroup matrices from device memory 6%, fed from threadgroup memory 13%, then fully unrolled so the accumulators stop spilling: **66–81%** of MLX.

### 2. A private personal-context layer

- Everything is exported and indexed on the Mac: 1,022 Apple Notes (about 94k words) and 196 YanReminders tasks. Nothing leaves it.
- **Hybrid search** (milestone 2): keyword (BM25) plus local embeddings (bge-small in MLX), fused, with a recency boost and AI-chat notes marked down. It found the right note for 10 of 10 note questions.
- **A reminders tool** answers date and status questions ("what did I finish yesterday?") that keyword search can't. With it, the 3B scores 0.91, nearly matching the 7B's 0.94 at 40% of the time.
- **Privacy rule while building it:** I graded from titles and model answers, never by reading note contents.

### 3. A swappable router

- One interface over four backends: the context layer, the local 3B, **Apple's on-device Foundation Model** (a small Swift program), and **Claude** through its API as the stand-in for the rented model.
- **Personal stays local:** the request uses the reminders tool, names a reminder, is in the first person, or is close to my own data in embedding space. When in doubt, it stays local.
- **Confidence routing** (milestone 5a): the 3B's *least* confident token predicts a bad answer (AUROC 0.73) far better than its average confidence (0.61). A wrong answer is fluent except where it guesses.

- **Newer local models** (milestone 8): on milestone 7's 191 fresh questions, every newer 4-bit model beat the 3B (3.12) clearly: Qwen3-4B-2507 3.64, Qwen3.5-4B 3.65, gemma-4-e4b 3.70, Qwen3.5-9B 3.86, and even the older 7B 3.56. The three new 4B-class models tie; Qwen3-4B-2507 is the fastest (2.6 s median, 2.6 GB). Swapped into the router, it lifts the routed grade from 3.61 to 4.02 at the same 78% on the Mac, more than every routing idea before it combined.

## Negative results (kept, because they are findings)

- **Fine-tuning on distilled answers** lowered quality (above).
- **Choosing between the 3B and Apple's model per request** (milestone 5b): they fail on different questions, and picking the better one each time would give 3.88. But no chooser learned from the question beat simply always using one model on the test set (3.24 against 3.40–3.44).
- **A learned difficulty signal** (milestone 6): on 386 graded questions, five confidence signals together beat the least confident token alone (AUROC 0.81 against 0.75, a gain that survives a bootstrap), and the question alone, before answering, reaches only 0.69. Milestone 7 tested it on 191 fresh questions with the decision rule committed in advance: the five-signal model was ahead again (0.72 against 0.68), but its 95% interval touched zero, so the router keeps the single signal. On those fresh questions the hand-written word rules scored best at their own share (78% on the Mac, 3.61), and even a perfect router would reach only 3.84 there against the cloud's 4.95: the local model, not the router, is the bottleneck.
- **Local verifiers** (milestone 5c): a 3B judge comparing both answers reached 3.48, a small gain for 3–4 s more per request. Agreement and self-checks were weak. The router stays word rules + confidence.

## Caveats

- The routing rules were tuned on the same 50 requests, so 86% and zero misroutes are optimistic; the confidence threshold was tuned on 100 separate questions.
- Claude grades answers that include Claude's own. Grading is blind and shuffled, and spot checks by hand agree with the extremes.
- One machine, one run per request, times exclude model loading. A few dollars of API in total (about $5 of it for the fine-tune data).

## What I would do next

- Switch the router to Qwen3-4B-2507 (milestone 8's pick), check it on the personal requests and the reminders tool, and recalibrate the confidence thresholds for it. Keep Qwen3.5-9B (3.86, but 6.9 s per answer) as an optional quality mode.
- A narrow-format fine-tune of the new model, graded by answers, not loss.
- Double buffering and wider loads in the Metal kernel.

## Layout and running it

| Folder | What |
|---|---|
| `bench/` | Speed and memory baseline |
| `ingest/` | Export notes (JXA) and reminders to `data/` (gitignored, personal) |
| `context/` | Search, reminders tool, answering, grading |
| `router/` | Backends, routing, confidence, learned difficulty, chooser, verifiers, Apple FM bridge |
| `finetune/` | LoRA data and training (adapters gitignored) |
| `metal/` | The hand-written matmul |
| `results/` | Findings per milestone (`findings-milestone-*.md`), numbers, chart |

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export HF_HOME=$PWD/.hf
.venv/bin/python bench/baseline.py        # milestone 1
.venv/bin/python router/run.py            # the router scorecard (needs data/ and, for the cloud, an Anthropic key in .env)
.venv/bin/python metal/matmul.py          # the kernel comparison
```

Personal data (`data/`, per-request answers) is never committed. The plan and milestones are in `plan.md`, the pitch in `project.md`.
