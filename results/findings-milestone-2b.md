# Milestone 2, second pass: tools, hybrid search, recency (2026-11-29)

## What changed

- **A reminders tool** (`context/reminders_tool.py`): for questions about time or status ("next three days", "yesterday", "in January", "before Christmas", "next week", "high priority", "still open", "still have"), it filters the reminders by due date, completion date, priority and title words, and hands the model an exact list, earliest first.
- **Hybrid search** (`context/search2.py`): BM25 keywords plus local embeddings (bge-small, 384 dimensions, on the GPU), merged by reciprocal rank fusion; newer passages count for more; notes that look like pasted AI chats are labelled as such and pushed down.
- **Test questions rewritten** to ask what the data can answer: 15 about reminders, marked exactly against keys computed from the reminders; 10 about notes, marked on whether search found the right note (by title). Marking never reads a note's text (`context/grade.py`; the key is in `data/`, not committed).

## Results (25 personal questions)

| | 3B, v1 (keywords) | 3B, v2 | 7B, v1 | 7B, v2 |
|---|---|---|---|---|
| Reminder questions, average score (of 15) | 0.55 | **0.91** | 0.64 | **0.94** |
| Reminder questions fully right | 7 | **12** | 8 | **12** |
| Note questions, right note found (of 10) | 9 | **10** | 9 | **10** |
| Note questions, found and answered | 9 | **10** | 8 | 9 |
| Median time per question | 1.1 s | 1.3 s | 2.6 s | 3.4 s |

## What this shows

1. **The tool did more than the bigger model.** Adding the reminders tool raised the 3B model from 0.55 to 0.91; going from 3B to 7B without it only reached 0.64. For personal questions, giving a small model the right data in the right shape matters more than making it bigger. That is the pitch's argument in miniature: the advantage is the personal context layer and the orchestration around the model, not raw model size.
2. **With the tool, the 3B is nearly as good as the 7B at 40% of the time** (0.91 vs 0.94; 1.3 s vs 3.4 s). The 3B is the right default on this Mac; the 7B is worth it only where answers need more judgement.
3. **Notes with clear titles are easy to find;** both searches found 9 or 10 of 10. The hard part of notes is the many untitled one-line jottings, which no test question targets yet.
4. **Long lists are still a weak spot.** "What did I finish yesterday?" has 18 answers; both models list only some of them, even when told to name every item. Next fix: for list questions, return the tool's list as the answer directly and let the model add only a sentence.

## Mistakes along the way (kept for honesty)

- The first time filter missed "high-priority" with a hyphen and listed every reminder.
- Lists were cut at 25 alphabetically, which could drop the nearest dates; now sorted by date.
- One answer key (question 9) expected a reminder whose title doesn't mention YanLearn; corrected.
