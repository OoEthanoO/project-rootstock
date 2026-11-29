# Milestone 4, part 1: fine-tuning the local model (2026-11-29) - a negative result

**Goal:** make the local 3B model good enough on general questions that more of them can stay on the Mac. **Result: three LoRA fine-tunes, all worse than the untouched model on the held-out questions.** The base model stays the default; no adapter is used by the router.

## Method

- **Training data, never the test questions:** Claude wrote 400 new general questions over 16 subjects (`finetune/make_data.py`); each was embedded and dropped if it was too close (cosine 0.85 or more) to one of the 25 test questions. Three were dropped (palindrome code, TCP vs UDP, SQL injection). About ten kept questions practise the same skill as a test question with different numbers (a Carnot engine at 500 K vs the test's 600 K): teaching the skill, not the answer.
- **Targets:** Claude Opus 5.5's answers to those questions (358 to train on, 39 held out).
- **Training:** LoRA on 16 layers of the 4-bit Qwen2.5-3B, MLX on the M2 Pro (batch 2 with gradient checkpointing; batch 4 ran out of the 16 GB), loss on the answers only, 540 steps (3 passes).
- **Grading:** the same 25 general questions and the same blind Claude judge as milestone 3.

## Results (25 held-out general questions)

| Model | Mean grade | Good (4+) | Median time |
|---|---|---|---|
| Base 3B | **3.40** | **12** | 1.4 s |
| Fine-tuned on Claude's full answers | 2.28 | 2 | 5.2 s |
| Same, earlier checkpoint (180 of 540 steps) | 2.72 | 4 | 5.9 s |
| Fine-tuned on Claude's short answers (at most 80 words) | 2.88 | 7 | 1.9 s |
| Apple's on-device model (for comparison) | 3.44 | 13 | 2.0 s |
| Claude (for comparison) | 4.92 | 25 | 4.7 s |

Held-out loss on the training kind of question fell from 1.83 to 1.31 with the first fine-tune, yet its graded answers got much worse.

## What this shows

1. **Imitating a big model teaches its form, not its knowledge.** After training on Claude's answers, the 3B wrote nearly three times as much (median 283 tokens against 100) with derivations, checks and caveats like Claude's, but it didn't know enough to fill them correctly: more words, more errors (a wrong step in the adiabatic derivation, a miscalculated check on x^x).
2. **Lower loss was the wrong signal.** Loss measures how well the model imitates the target text. It went down while correctness went down too. Only grading the answers caught it.
3. **Short targets fixed the length but broke reasoning.** Trained to answer in at most 80 words, the model got some short facts better (Carnot efficiency, handshakes, the palindrome function, pKa) but stopped working through problems that need steps (x^x 5 → 2, the rod's moment of inertia 5 → 1).
4. **A few hundred examples are not enough to add knowledge to a 3B model,** and they can disturb what it already does well. Fine-tuning is better suited to teaching a format or a narrow task than to making a small model generally smarter.

## Caveats

- One judge run per answer, 25 questions: a difference of about 0.5 in the mean is near the noise. But all three fine-tunes landed below the base model, so the direction is clear.
- One model size, one learning rate, one LoRA setup. Larger data, a lower learning rate or training only on the questions the base model gets wrong might do better.
- Cost so far: about $5 of Claude API time for the questions, two sets of answers and the grading.

## What it means for Rootstock

The router keeps the base 3B. The better levers for keeping more on the Mac are now:
- choosing per request between the 3B and Apple's model (milestone 3: at least one is good on 18 of 25);
- the 7B for general questions where quality matters more than speed;
- a narrow fine-tune for one format the local model must follow exactly (for example, the reminders answers), measured by grading, never by loss.
