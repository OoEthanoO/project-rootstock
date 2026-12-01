# Milestone 7: fixed before any test data exists (2026-12-01)

Milestone 6 trained difficulty models on 386 graded questions. Its 25-question test set was too small
to say whether they help. Milestone 7 builds a fresh test set and applies those models **unchanged**.

**Test set.** About 200 new general questions written in the style of the 25 hand-written test
requests (short, as a student would type them). Any question closer than cosine 0.75 to a training
or old test question, or 0.85 to another new one, is dropped before anything answers it.

**Answers and grades.** The 3B answers with its confidence recorded; Claude answers as the cloud;
Claude grades every answer blind with milestone 3's prompt, local and cloud shuffled together.

**Models.** Trained on milestone 6's 386 questions with milestone 6's code and regularisation;
no retraining or tuning on the new questions.

**Primary question.** Is the five-signal confidence model better than min token logprob alone?
- *Yes* only if its AUROC on the new questions is higher **and** the 95% paired-bootstrap interval
  of the difference (1,000 resamples) is entirely above zero. Then the router switches to it.
- Otherwise the router keeps min_logprob, and the finding says the gain did not hold up.

**Secondary (reported, not decided on).** The question-only model and "both"; mean grade at equal
share kept on the Mac (25%, 50%, 72%, 80%) against milestone 3's word rules at their own share.
