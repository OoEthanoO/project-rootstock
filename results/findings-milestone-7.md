# Milestone 7: a fresh test set for the difficulty models (2026-12-01)

**Question:** does milestone 6's five-signal confidence model really beat the single signal (the answer's least confident token)? Its 25-question test set was too small to say. The rules were fixed and committed before any of this data existed (`results/milestone-7-prereg.md`, commit 52a93a1).

## Method (`router/freshtest.py`)

- **191 new general questions.** Claude wrote 256 in the style of the 25 hand-written test requests, 32 for each of eight topics. Every one within cosine 0.75 of milestone 6's 386 training questions or the old test questions was dropped, as was any within 0.85 of another new one. 65 were dropped: most technical questions resembled earlier ones, so the set leans to history, biology, literature and everyday life (13–23 each for computers, programming, math and physical science).
- **Answers:** the 3B with its confidence recorded; Claude as the cloud (the router's cloud backend, unchanged).
- **Grades:** Claude graded all 382 answers blind with milestone 3's prompt, local and cloud shuffled together. The 3B: mean 3.12, 79 of 191 good (41%). The cloud: 4.95, 191 good.
- **Models:** milestone 6's four, trained on its 386 questions with its regularisation, not retrained or tuned here.

## Results

| Signal | AUROC on the 191 | Difference from min_logprob, 95% interval |
|---|---|---|
| min token logprob (milestone 5a) | 0.680 | |
| Question: embedding + surface | 0.631 | −0.150 to +0.045 |
| **Answer: all five confidence signals** | **0.724** | **−0.007 to +0.094** |
| Both | 0.634 | −0.127 to +0.034 |

**Primary decision (pre-registered): keep min_logprob.** The five-signal model is ahead by 0.044, in the same direction as milestone 6's cross-validation, but its interval reaches just below zero, so by the rule written in advance the gain did not hold up.

Mean grade when a given share of the 191 stays on the Mac and the rest goes to the cloud:

| Kept on the Mac | 25% | 50% | 78% | 80% | 90% |
|---|---|---|---|---|---|
| min_logprob | 4.63 | 4.14 | 3.53 | 3.51 | 3.31 |
| All five confidence signals | 4.61 | 4.18 | 3.57 | 3.52 | 3.34 |
| Question only | 4.59 | 4.12 | 3.56 | 3.53 | 3.31 |
| Both | 4.61 | 4.09 | 3.58 | 3.53 | 3.35 |
| **Word rules (milestone 3), at their own 78%** | | | **3.61** | | |
| A perfect router (knows every grade) | 4.82 | 4.49 | 3.84 | 3.78 | |

## What this shows

1. **The five-signal model is probably a little better, and not proven.** Two independent sets point the same way (+0.05 in cross-validation, +0.04 here), but neither interval clears zero by enough to switch on. The router stays on min_logprob; a third, larger set would settle it.
2. **The question-based models did not carry over.** Trained on milestone 4's mostly technical questions, the embedding features fell from 0.69 in cross-validation to 0.63 on a set that leans to the humanities. Judging from the answer (confidence) travels between topics; judging from what the question looks like does not.
3. **The hand-written word rules held up best at their own share.** On questions nobody tuned them on, they kept 78% on the Mac at 3.61, slightly above every learned method at the same share (3.53–3.58). Milestone 3 warned they were tuned on its own 50 requests; on 191 fresh ones they still work.
4. **The bottleneck is the local model, not the router.** Even a perfect router keeping 78% on the Mac would score only 3.84, against the cloud's 4.95: the 3B answers only 41% of these questions well. The routers differ by a few hundredths; a better local model would move every number.

## Caveats

- Claude wrote the questions, answered as the cloud, and graded both, blind. The judge may favour its own style; the 0.4-point gap between the best router and a perfect one is small next to the 1.8 between local and cloud.
- The filter that kept the set fresh also skewed its topics; the shares by topic are in `results/fresh-test.json`.
- The pre-registration listed shares of 25, 50, 72 and 80%: 72% was a guess at the word rules' share, which turned out to be 78% on these questions, so that column uses 78%. A 90% column was added.
- About $4–5 of API for the questions, 191 cloud answers and 382 grades.
