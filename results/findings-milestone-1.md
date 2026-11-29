# Milestone 1 findings (2026-11-29)

Apple M2 Pro, 16 GB. Full numbers in `baseline.md`; raw data in `baseline.json`.

## 1. Generating text is limited by memory bandwidth, not compute

Every generated token reads the whole model from memory once. Multiplying each model's size by its generation speed (short question) gives the memory traffic it achieves:

| Model | Size on disk | Generation tok/s | Memory traffic |
|---|---|---|---|
| Qwen2.5-0.5B | 0.28 GB | 285 | about 80 GB/s |
| Qwen2.5-1.5B | 0.86 GB | 158 | about 136 GB/s |
| Qwen2.5-3B | 1.71 GB | 89 | about 153 GB/s |
| Qwen2.5-7B | 4.20 GB | 43 | about 181 GB/s |

The M2 Pro's memory bandwidth is about 200 GB/s, so the 7B model runs at roughly 90% of what the memory can deliver. Bigger models get closer to the limit; the smallest is held back by fixed per-token overheads instead. This is the same lesson as Bare Metal Bard (memory, not arithmetic, is the bottleneck), now on Apple's GPU. **Consequence for the pitch:** on-device speed is set by model size in bytes, which is why the models have to be designed for the hardware (small, quantised) rather than shrunk afterwards.

## 2. Reading context is the slow part for bigger models

Reading 1,542 tokens of notes before answering took 0.36 s on the 0.5B model and 4.7 s on the 7B model (prefill 4,263 vs 326 tokens a second). For the personal context layer (milestone 2), that means **retrieval must keep prompts short**: send the few notes that matter, not everything.

## 3. Every size fits comfortably

Peak memory ranged from 0.4 GB (0.5B) to 5.2 GB (7B with long context), out of 16 GB. A 7B model can run alongside normal apps.

## 4. Quality: too early to judge

- All four found the right room (142) in the long-context task.
- On "what does a GPU register do", the 0.5B and 1.5B answers were vague or wrong; the 7B answer was closest.
- The reasoning task (16 people, handshakes; answer 120) hit the 256-token limit before three of the four models finished; only the 0.5B model reached 120 in time. The limit was too low for step-by-step answers, so this is not a quality result.

Quality is graded properly from milestone 2, on the 50 requests (`requests/draft.md`).

## Notes on the method

- Load times in `baseline.json` include the first download, so they are not comparable; they are not used.
- Each task ran once after a warm-up; repeat runs would give spreads.
