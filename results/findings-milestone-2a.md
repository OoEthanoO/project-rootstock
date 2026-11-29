# Milestone 2, first pass: keyword search over notes and reminders (2026-11-29)

Data, on this Mac only: 1,022 Apple Notes (about 94,000 words) and 196 YanReminders reminders (44 open), exported by `ingest/notes.py` and `ingest/reminders.py` into `data/` (not committed). Search: BM25 keyword ranking over 120-word passages (`context/search.py`), top 5 passages per request. Answers: `context/answer.py`, a local 4-bit Qwen2.5 model told to use only the passages. The answers themselves stay out of git, because they contain personal details.

## Scores on the 25 personal requests (graded by hand)

| | Qwen2.5-3B | Qwen2.5-7B |
|---|---|---|
| Right or partly right | 7 | 6 |
| Correctly said "I can't find that" (not in the data) | 9 | 13 |
| Invented or wrong | 7 | 3 |
| Search missed an answer that is in the data | 2 | 3 |
| Median time per request | 1.3 s | 2.6 s |

(7B column: the same grading; its extra "can't find" answers include two the 3B got partly right.)

## What this shows

1. **The bigger model invents far less.** Shown the same passages, the 7B model said "I can't find that" where the 3B made things up (a physics mock "scored A", a motor port, stale fundraising totals). For personal answers, a wrong answer is worse than no answer, so this matters more than speed.
2. **Keyword search can't answer questions about time.** "What's due in the next three days?" and "what did I work on this week?" need dates, not words. The reminders have due dates; they need a structured query (a tool: filter by date and status), not search.
3. **Old and junk notes pollute answers.** An old note gave a fundraising total from long ago; an old AI-chat note produced a nonsense study plan. Recency should count, and pasted AI chats should be filtered or marked.
4. **The test set has to match the data.** Many drafted requests ask about things that live in other places (code, applications, this project's own notes), not in Notes or reminders. Ethan should edit `requests/draft.md` so the personal half asks what his data can answer.
5. **Speed is fine.** Search takes milliseconds; a whole answer takes 1-3 s with the 3B model and 2-4 s with the 7B, because only five short passages are sent (milestone 1's finding).

## Next (milestone 2, second pass)

- A reminders tool: due-date and status filters the model can call, for time questions.
- Recency weighting and an AI-chat filter in search.
- Semantic search (local embeddings) beside BM25, compared on the same requests.
- Re-grade after Ethan's edits to the requests.
