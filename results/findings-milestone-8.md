# Milestone 8: newer small local models (2026-12-01)

**Question:** milestone 7 found the local model, not the router, is the bottleneck: the Qwen2.5 3B answers only 41% of the 191 fresh questions well. Do newer small models that fit the 16 GB M2 Pro do better, and at what cost in speed and memory?

## Method (`router/models.py`)

- **The same 191 fresh questions as milestone 7**, the same instruction (`GENERAL_INSTRUCTION`), the same 400-token cap, greedy decoding. Models with a thinking mode answer with it off, so every model answers directly, as the 3B does. All 955 answers were checked for leaked thinking; none was found.
- **Five candidates**, all 4-bit MLX: Qwen3-4B-Instruct-2507, Qwen3.5-4B, gemma-4-e4b-it, Qwen3.5-9B, and the Qwen2.5-7B from milestone 1.
- **Grades:** Claude graded all 955 answers blind with milestone 3's prompt, the five models shuffled together. The 3B's grades are milestone 7's.
- **Routing** (`router/models.py routed`): each model dropped into the router as the local backend for general questions, milestone 3's word rules unchanged (78% kept on the Mac), cloud for the rest.

## Results

| Model | Mean grade | Good (4–5) | vs the 3B, 95% interval | Median time | Tokens/s | Peak memory |
|---|---|---|---|---|---|---|
| Qwen2.5-3B (milestones 1–7) | 3.12 | 41% | | | 89 (m1) | |
| **Qwen3-4B-Instruct-2507** | **3.64** | 60% | +0.40 to +0.67 | **2.6 s** | **64** | **2.6 GB** |
| Qwen3.5-4B | 3.65 | 61% | +0.37 to +0.70 | 3.5 s | 59 | 2.7 GB |
| gemma-4-e4b | 3.70 | 67% | +0.43 to +0.74 | 3.5 s | 50 | 4.5 GB |
| Qwen3.5-9B | **3.86** | 67% | +0.58 to +0.91 | 6.9 s | 32 | 5.4 GB |
| Qwen2.5-7B | 3.56 | 58% | +0.31 to +0.58 | 3.9 s | 40 | 4.6 GB |
| Cloud (Claude) | 4.95 | 100% | | 4.7 s (m3) | | |

Against the smallest new model (Qwen3-4B-2507), paired bootstrap: Qwen3.5-4B −0.12 to +0.13, gemma-4 −0.08 to +0.19, Qwen2.5-7B −0.20 to +0.05 (all indistinguishable), **Qwen3.5-9B +0.09 to +0.34** (the only one clearly better).

With each model as the router's local backend (word rules, 78% on the Mac):

| Local model | Mean grade, routed | Mean of the 78% kept |
|---|---|---|
| Qwen2.5-3B | 3.61 | 3.24 |
| Qwen3-4B-2507 | 4.02 | 3.77 |
| Qwen3.5-4B | 3.98 | 3.72 |
| gemma-4-e4b | 4.05 | 3.81 |
| Qwen3.5-9B | **4.19** | 3.99 |
| Qwen2.5-7B | 3.90 | 3.62 |

## What this shows

1. **Swapping the local model beats every routing idea so far.** Every newer model beats the 3B with an interval well clear of zero. A newer 4B lifts the routed grade from 3.61 to about 4.0 at the same 78% on the Mac. Milestones 5–7 moved routed quality by hundredths; this moves it by 0.4. It confirms milestone 7's diagnosis.
2. **A year of model progress beats size.** The 2025–26 4B models (2.6 GB) match or beat the older 7B (4.6 GB), at 1.6× its speed.
3. **The four small new models are a tie.** Qwen3-4B-2507, Qwen3.5-4B and gemma-4 are within 0.06 of each other, with overlapping intervals. Qwen3-4B-2507 is the fastest and smallest of them, and never hit the token cap.
4. **The 9B is the only clear step up, and it costs speed.** It is 0.22 better than Qwen3-4B-2507, but its median answer takes 6.9 s, slower than the cloud's 4.7 s. That gives up the speed advantage that justifies answering on the Mac. It fits a "quality when idle or plugged in" mode, not the default.
5. **The gap to the cloud is still 1.0–1.3 points.** The best local model alone reaches 3.86 against 4.95. Routing still matters for the hard 20–30%.

**Recommendation:** make Qwen3-4B-Instruct-2507 the router's local general model, and keep the 9B as an optional high-quality mode.

## Not yet done (the next milestone)

- **Switch the router's backend.** The router code still uses the 3B; this milestone only measured.
- **Personal questions.** The local backend also answers personal questions with the reminders tool and search (milestone 2b). The new model hasn't been graded on the 25 personal requests or the tool calls.
- **Recalibrate confidence routing.** The min-logprob thresholds (milestones 5a–7) were fitted to the 3B's logprobs and don't transfer to another model.

## Caveats

- Claude wrote the questions, answered as the cloud, and graded every answer, blind. Newer models may write more like Claude and be graded up for it.
- The question set leans to the humanities (see milestone 7), and one Claude judge pass per answer adds noise; differences under about 0.15 between models are within it.
- Timings are on a shared M2 Pro (16 GB), one run each; the speed order is clear, the exact figures are not.
- About $3–4 of API for the 955 grades (estimated from milestone 7's cost; not read from the billing page).
