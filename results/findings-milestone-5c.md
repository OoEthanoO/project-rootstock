# Milestone 5, part 3: verifiers that look at the answers (2026-11-29)

**Question:** part 2 showed the better of the 3B and Apple's model can't be predicted from the question. If both models answer first, can a cheap check of the *answers* pick the better one, or tell when to go to the cloud?

## Method (`router/verify.py`)

Everything runs on the Mac with the 3B as the checker, and no API calls (all grades came from parts 1 and 2):

- **Judge:** the 3B reads the request and both answers and says which is better. It is asked in both orders and P("A") is averaged, because it has a position bias: P(first) averages 0.44, so it leans towards the second answer.
- **Agreement:** cosine similarity of the two answers (bge embeddings).
- **Self-check:** the 3B's P("Yes") that its own answer is correct.

Thresholds were set on the 100 calibration questions only, then applied once to the 25 test questions. Cost on the Mac: about 1.8 s of checking per request, on top of both models answering.

## 1. Choosing 3B vs Apple: a small real signal

On the 43 calibration questions where the two grades differ, the judge picks the better answer 65% of the time (AUROC 0.74).

| Test (25) | Mean | Good |
|---|---|---|
| Always the 3B | 3.40 | 12 |
| Always Apple | 3.44 | 13 |
| Part 2's question-based chooser | 3.24 | 11 |
| **Judge (cut chosen on calibration)** | **3.48** | **14** |
| Oracle | 3.88 | 18 |

The judge is the first chooser that doesn't lose on test, but it captures only about a fifth of the oracle's headroom. Two more good answers out of 25 is within noise.

## 2. Mac vs cloud: agreement adds little to confidence

AUROC for "the 3B's answer is good" on calibration:

| Signal | AUROC |
|---|---|
| min_logprob (part 1) | 0.73 |
| Agreement with Apple | 0.61 |
| Self-check | 0.54 |
| Judge preference | 0.53 |
| **Confidence + agreement** (rank average) | **0.75** |

- At the same 80%-good rule, confidence + agreement keeps 8 of 25 test requests on the Mac: mean 4.64, 23 good.
- Confidence alone at 8 kept gives 4.60, 23 good. That is the same point on the curve.
- The 3B can't grade itself: the self-check is close to chance, and it says "Yes" almost always.

## Conclusion

- Looking at the answers beats looking at the question, but only slightly. A 3B checker is too weak to recover most of the gap between the two on-device models.
- It isn't worth the cost: running both models plus the judge makes every request about 3-4 s slower, for roughly +0.08 on average.
- **The router stays as it is:** word rules for privacy, then the 3B's own confidence (part 1) as the dial between Mac and cloud.
- What would move this further is a stronger local checker (a 7B, once memory allows) or a checker trained on these grades. Both are later work, not this milestone.

## Caveats

- 25 test questions; differences under about 0.2 are noise.
- The checker is the same 3B that wrote one of the answers, which may favour its own style.
