# Milestone 6: a learned difficulty signal (2026-12-01)

**Question:** can a model learned from graded answers decide which general requests the Mac should answer, better than milestone 5a's single signal (the answer's least confident token)? And can it decide from the question alone, before the 3B spends time answering?

## Method (`router/difficulty.py`)

- **More graded data.** The 3B answered the remaining 286 of milestone 4's new questions (all far from the test set, cosine < 0.75), recording its confidence; Claude graded them blind with the same prompt as before (mean 3.33, 140 good). With milestone 5a's 100, that is **386 training questions, 196 good**.
- **Three kinds of input**, each an L2-regularised logistic regression in numpy:
  - *Before answering:* the question's embedding (bge-small, on the Mac) plus surface features (length, numbers, "write / derive / why / how…").
  - *After answering:* five confidence signals (min and mean token log-probability, share of tokens below 50%, mean entropy, answer length).
  - *Both.*
- Regularisation chosen by 5-fold cross-validation on the training questions. The 25 general test questions (12 that the 3B answers well) are touched once, at the end.
- A paired bootstrap (1,000 resamples) over the training questions' out-of-fold scores asks whether each method's AUROC is really above min_logprob's.

## Results

How well each separates good local answers from bad (AUROC; 0.5 is chance):

| Signal | Training, cross-validated (386) | Difference from min_logprob, 95% interval | Test (25) |
|---|---|---|---|
| min token logprob (milestone 5a) | 0.753 | | 0.673 |
| Question: surface words | 0.664 | −0.155 to −0.015 | 0.407 |
| Question: embedding + surface | 0.689 | −0.126 to −0.002 | 0.641 |
| **Answer: all five confidence signals** | **0.806** | **+0.024 to +0.085** | 0.628 |
| Both | 0.759 | −0.049 to +0.060 | 0.744 |

Mean grade on the 25 test questions when the *k* most confident stay on the Mac and the rest go to the cloud:

| Kept on the Mac | 5 | 10 | 15 | 18 | 20 |
|---|---|---|---|---|---|
| min_logprob | 4.72 | 4.40 | 4.04 | 3.80 | 3.68 |
| All five confidence signals | 4.80 | 4.36 | 4.04 | 3.84 | 3.72 |
| Question only | 4.64 | 4.44 | 4.12 | 3.84 | 3.72 |
| Both | 4.64 | **4.60** | **4.16** | **4.00** | 3.76 |
| Word rules (milestone 3) | | | | 4.04 | |

## What this shows

1. **The answer knows more than the question.** Difficulty can partly be predicted before answering (0.69 from the question's embedding, well above chance), but clearly less well than from the 3B's own confidence once it has answered. Routing before answering would save the local 1–4 s on hard questions, at a real cost in accuracy.
2. **More confidence signals beat one, with enough data.** On 386 questions, combining all five signals is reliably better than the least confident token alone (+0.05 AUROC, interval excludes zero). With 100 questions (milestone 5a) the same model looked even better in cross-validation and fell apart on test: it needs the data.
3. **The 25 test questions cannot rank these methods.** Their AUROCs swing by ±0.1 with one or two answers, and the ordering on test disagrees with the ordering on 386 training questions. At equal share kept on the Mac, every learned method lands within about 0.2 of the others, and at 18 kept none beats milestone 3's hand-written word rules (4.04).
4. **Decision:** the router keeps word rules + min_logprob for now. The five-signal model is the better signal on the evidence that has the most data behind it, but adopting it should wait for a test set large enough to confirm it: about 150–200 fresh questions would make a 0.05 AUROC difference visible.

## Caveats

- Training questions come from one generator (Claude in milestone 4), test questions were written by hand; that difference in style is likely part of why test and cross-validation disagree.
- Claude grades the 3B's answers, as in every milestone; the grading prompt is unchanged.
- About $2 of API for the 286 grades.
