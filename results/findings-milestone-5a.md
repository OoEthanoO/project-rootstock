# Milestone 5, part 1: confidence routing (2026-11-29)

**Question:** can the local model's own confidence decide which general requests stay on the Mac, instead of hand-written word rules?

## Method (`router/confidence.py`)

- For every answer, the local 3B records how likely it thought each token it wrote was. Four signals per answer: mean and minimum token log-probability, share of tokens below 50%, mean entropy.
- **Calibration:** 100 new general questions from milestone 4 (none within cosine 0.75 of a test question). The 3B answered them; Claude graded them blind (mean 3.43, 56 good). The signal and its threshold were chosen here only.
- **Test:** the 25 general test questions, routed with that threshold unchanged. The 3B's answers were identical, word for word, to the ones graded in milestone 3, so those grades are reused (as are Claude's).
- Personal requests always stay on the Mac and are not part of this.

## Results

How well each signal separates good answers from bad on the calibration set (AUROC: 0.5 is chance, 1.0 perfect):

| Signal | AUROC |
|---|---|
| **Lowest token confidence in the answer** | **0.73** |
| Share of tokens below 50% | 0.64 |
| Mean entropy | 0.61 |
| Mean token confidence | 0.61 |

On the 25 test questions:

| Router | General kept on the Mac | Mean grade | Good (4+) |
|---|---|---|---|
| Everything local | 25 | 3.40 | 12 |
| Word rules (milestone 3) | 18 | 4.04 | 18 |
| Confidence, threshold for 70% good on calibration | 13 | 4.24 | 20 |
| Confidence, threshold for 80% good on calibration | 6 | 4.72 | 24 |
| Word rules AND confident | 4 | 4.88 | 25 |
| Everything to the cloud | 0 | 4.92 | 25 |

Over all 50 requests (the 25 personal ones always on the Mac), that is a dial from **100% on the Mac at 3.40** to **50% at 4.92**: word rules sit at 86% and 4.04; confidence at 76% and 4.24, or 62% and 4.72.

Chart: `results/confidence-curve.svg` (mean grade against general requests kept on the Mac, as the threshold moves).

## What this shows

1. **The weakest moment of an answer is the signal.** One token the model was unsure of predicts a bad answer better than its average confidence (0.73 against 0.61). A wrong answer is usually fluent except at the point where it guesses.
2. **The signal is real but modest.** At the same share kept local, confidence is about as good as the hand-written word rules (16 local: 4.00; the rules at 18 local: 4.04). Its advantages: it needs no word list written for these particular questions, and it is a dial: one threshold sets how much quality to trade for privacy and cost.
3. **The pitch's trade-off, measured.** Every step of quality above the local model costs on-device share. The router can't yet tell good local answers from bad ones well enough to have both; a better local model (or a better confidence signal) moves the whole curve up.
4. **Combining signals helps only at the strict end:** rules AND confidence kept 4 local at 4.88; rules OR confidence did worse than either alone.

## Caveats

- 100 calibration and 25 test questions: the thresholds and AUROCs are rough, and the curve's steps are single questions.
- Claude grades answers that include its own; the same judge prompt as milestone 3, blind to the backend.
- About $1 of API time for the 100 grades.
