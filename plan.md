# Project Rootstock: the miniature

**Founder:** Ethan. **Hardware:** MacBook Pro, M2 Pro, 16 GB.

The pitch (`project.md`) is Apple-scale: Apple's own models, designed for its silicon, with private personal context, and the rented model made swappable and then retired. The miniature builds the same three layers on one Mac and measures them. The headline result is **the share of real requests answered on the device, privately, at acceptable quality**.

## The three layers

| Pitch layer | The miniature | What it proves |
|---|---|---|
| A model family built for the hardware | A small open model (about 0.5–3B parameters) run and fine-tuned on Apple silicon with MLX, quantized to fit in memory; later, one hot kernel written in Metal by hand (Bare Metal Bard's lessons, moved from CUDA to Apple's GPU) | How fast and how small a useful model can be on an M2 Pro: tokens per second, memory, quality |
| A personal context layer | An on-device index of your own data (notes, files, YanReminders tasks, calendar), with embeddings computed locally; nothing leaves the Mac | Answers that need *your* context, which a cloud model can't have |
| A swappable architecture | A router behind one interface: local model, Apple's on-device Foundation Models, or a cloud model; it decides per request and logs why | The dependency becomes a measured, shrinking share instead of a fixed one |

## The scorecard (the same as the pitch's)

1. **Share answered on device:** the percentage of a fixed set of real requests that never leave the Mac.
2. **Quality:** each answer graded on the same set against the cloud model's answer.
3. **Latency and memory:** time to the first token, tokens per second, peak memory.
4. **Privacy:** what data a request needed, and whether any of it left the Mac (should be none for on-device answers).

## Milestones

1. **Baseline.** *(Done 2026-11-29 except the requests, which are drafted for review: `results/findings-milestone-1.md`.)* Install MLX; run a 4-bit small model on the Mac; record tokens per second and memory. Write 50 real requests from your own life (school, YanLearn, robotics), half of which need personal context.
2. **Context layer.** *(Done 2026-11-29: `results/findings-milestone-2a.md` and `-2b.md`; reminder questions 0.55 → 0.91 with the 3B model.)* Index a folder of your own notes and your reminders locally; answer the context half of the requests with retrieval + the local model; grade them.
3. **Router.** *(Done 2026-11-29: `results/findings-milestone-3.md`; 86% on the Mac, 0 personal requests off it, general grade 4.04 vs 3.40 local-only.)* One interface over local model / Apple Foundation Models / cloud; a simple rule first (needs personal data → stay local; long reasoning → cloud), then measure the scorecard.
4. **Built for the hardware.** *(Done 2026-11-29: fine-tune a negative result, `results/findings-milestone-4a.md`; Metal matmul at 66-81% of MLX, `results/findings-milestone-4b.md`.)* Fine-tune the small model (LoRA in MLX) on the requests it got wrong; then write one Metal kernel (matrix multiply, as in Bare Metal Bard) and compare it with MLX's.
5. **Retire the dependency.** *(Part 1 done 2026-11-29, confidence routing: `results/findings-milestone-5a.md`, chart `results/confidence-curve.svg`. Part 2, choosing 3B vs Apple per request: a negative result, `results/findings-milestone-5b.md`. Part 3, verifiers on the answers (3B judge, agreement, self-check): small gain, not worth the latency, `results/findings-milestone-5c.md`.)* Re-run the scorecard after each improvement; plot the on-device share going up over time. That chart is the project's result.

6. **A learned difficulty signal.** *(Done 2026-12-01: `results/findings-milestone-6.md`.)* 286 more graded questions (386 in all); five confidence signals together beat min_logprob in cross-validation (0.81 vs 0.75 AUROC), the question alone reaches 0.69; the 25 test questions are too few to confirm it, so the router is unchanged. Next: a fresh 150–200-question test set.

7. **A fresh test set.** *(Done 2026-12-01: `results/findings-milestone-7.md`, pre-registered in `results/milestone-7-prereg.md`.)* 191 new questions, milestone 6's models frozen: five signals 0.72 vs min_logprob 0.68, interval touching zero, so the router keeps min_logprob. Word rules held up best at their own share (78%, 3.61); a perfect router would reach 3.84, the cloud 4.95. Next: a better local model.
8. **Newer local models.** *(Done 2026-12-01: `results/findings-milestone-8.md`.)* Five 4-bit models on milestone 7's 191 questions, graded blind: Qwen3-4B-2507 3.64, Qwen3.5-4B 3.65, gemma-4-e4b 3.70, Qwen3.5-9B 3.86, Qwen2.5-7B 3.56, against the 3B's 3.12; all clear of the 3B. As the router's local backend (word rules, 78% on the Mac): 3.61 → 4.02 with Qwen3-4B-2507, 4.19 with the 9B (but 6.9 s per answer, slower than the cloud). Next: switch the router to Qwen3-4B-2507, grade it on the personal requests and the reminders tool, recalibrate the confidence thresholds.

## Decisions (2026-11-29, delegated to me by the founder)

- **What it's for:** a portfolio piece and interview material first, then the material for the "On-Device AI & Foundation Models" course. Not a product for now.
- **Time:** about 3 hours a week in December, about 1 a week in January and February, more from March.
- **The "rented" stand-in:** Claude, through its API, from milestone 3 on.

## Setup

- `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Models download into `.hf/` (set `HF_HOME=$PWD/.hf`); neither `.venv` nor `.hf` is committed.
- Milestone 1: `.venv/bin/python bench/baseline.py` writes `results/baseline.md` and `.json`.
