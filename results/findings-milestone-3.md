# Milestone 3: the router (2026-11-29)

One interface over four backends (`router/backends.py`): the personal context layer with a local 3B model, the local 3B model alone, Apple's on-device Foundation Model (`router/apple/afm`, a 60 KB Swift program; macOS ships the model), and Claude Opus 5.5 through the API as the stand-in for the "rented" model. `router/route.py` decides per request and logs why; `router/run.py` runs all 50 requests and asserts on every one that no personal request leaves the Mac.

## The scorecard

| Measure | Result |
|---|---|
| **Requests answered on the Mac** | **43 of 50 (86%)** |
| Personal requests sent off the Mac | **0 of 25** (checked on every request) |
| General answers graded good (4 or 5 of 5) | 18 of 25 with routing, vs 12 local-only and 25 cloud-only |
| Mean grade, general requests | 4.04 routed; 3.40 local 3B; 3.44 Apple; 4.92 Claude |
| Median time | 1.3 s on the Mac; 4.7 s in the cloud; 10 ms to decide |

## How the router decides

1. **Personal stays on the Mac**, if any of: the reminders tool fires; the request names one of the user's reminders; it is in the first person (not counting "give me", "tell me"); or it matches the user's own notes and reminders at embedding similarity 0.70 or more.
2. **When in doubt, stay on the Mac:** a hard request that is fairly close to the user's data (0.65 to 0.70) is answered locally, never in the cloud.
3. **Hard general requests go to the cloud** (code, regexes, derivations, comparisons, "explain how", estimates).
4. **Everything else is answered locally.**

## What this shows

1. **Privacy can be enforced, not just intended.** The first rules (first person only) would have treated 6 of 25 personal requests as general, including "When is the Bolton qualifier?". A personal request that also looked hard would have gone to the cloud. Matching the request against the user's own data fixed all six, and a check on every request now stops the run if a personal request ever leaves.
2. **The cloud is clearly better on general questions** (4.92 vs about 3.4), and it is what lifts the router from 12 to 18 good answers out of 25. The local share costs quality on 7 general requests.
3. **Word rules are a weak judge of difficulty.** They sent the right things to the cloud (the regex scored 1 locally and 5 in the cloud; "compare MLX and PyTorch" 2 and 5), but kept 7 requests local that the local model answered poorly (pKa, LoRA, adiabatic cooling) and sent one to the cloud that the local model got right (the derivation). Two of the seven were kept local on purpose by the privacy rule.
4. **The two on-device models fail on different things.** The 3B wrote a broken palindrome function (2) where Apple's model was right (5); Apple's model got the x^x derivative wrong (2) where the 3B was right (5). At least one of them scored 4+ on 18 of the 25. Choosing the better on-device model per request would match the routed score without the cloud, if the choice can be made well.

## Caveats

- **The rules were tuned on these same 50 requests**, so 86% and zero misroutes are optimistic. They need checking on new requests.
- **The judge is Claude grading answers that include Claude's own,** blind to which backend wrote each one. It may still favour its own style. The order was shuffled and backend names hidden; spot checks by hand agree with the extreme grades (the 1 for the regex, the 5s for exact answers).
- One run per request; times include model generation only, not loading.

## Next (milestone 4 and beyond)

- Replace the word rules for difficulty with something learned: the local model rating its own confidence, or a small classifier trained on these graded answers.
- Pick between the 3B and Apple's model per request (they fail differently).
- Fine-tune the local model (LoRA in MLX) on the general requests it answered poorly, then re-run this scorecard: the on-device share should rise without the grade falling.
