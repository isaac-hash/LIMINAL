
## X. Frontier models alone: Claude Opus 5.5 and GPT-6.1 Sol (2026-12-23)

`scripts/frontier_check.py` (`run`, `score`, `signp`, `cascade`); results in `results/frontier/`. Same prompts, reasoning on,
temperature 1.0 and 16k cap as Sonnet 5.5. Opus 5.6 and GPT-6.2/6.3 were not reachable: the OpenRouter account allows
zero-data-retention providers only, and those models had none. Spend $21.03.

| set (n) | Opus 5.5 | GPT-6.1 Sol | Sonnet 5.5 | DeepSeek alone | DeepSeek + LIMINAL |
|---|---|---|---|---|---|
| Uncertain claims (150) | 0.593 ($23.43/1k) | 0.607 ($3.69) | 0.533 (first 60) | 0.493 | **0.803** ($0.91) |
| Real-world uncertain (150) | 0.560 ($43.57) | 0.573 ($10.87) | 0.527 | 0.247* | **0.667** ($1.27) |
| Uncertain arithmetic (100) | 0.690 ($30.35) | 0.670 ($9.23) | 0.700 | 0.530 | **0.910** ($0.38) |
| RAMDocs test (250, outside) | **0.716** ($15.38) | 0.604 ($3.96) | 0.624 | 0.564 | 0.553 ($0.23) |

*DeepSeek alone before the 48k re-run (0.473 with it).

Sign tests, LIMINAL pair vs model (questions where exactly one is right; pair = majority of seeds):
uncertain claims Opus 40/10 p<0.001, GPT 38/9 p<0.001; real-world Opus 29/11 p=0.006, GPT 31/17 p=0.06;
arithmetic Opus 23/1, GPT 24/0 (p<0.001); RAMDocs: Opus wins 55/18 (p<0.001), GPT 45/36 (p=0.37).

RAMDocs cascade (DeepSeek alone and DeepSeek + LIMINAL agree -> answer; else escalate, 48% escalated):
to Opus 0.689 at $9.60/1k (Opus alone 0.716 at $15.38; cascade 3/10 vs Opus, p=0.09);
to GPT-6.1 Sol 0.628 at $3.71 (GPT alone 0.604 at $3.96); to Sonnet 0.648 at $4.95 (Sonnet alone 0.624).

Reading: on conflicting-evidence questions where reliabilities are cued (our three suites) DeepSeek + LIMINAL beats
both frontier models by 9-24 points at 1-4% of Opus's cost. On RAMDocs, Opus 5.5 is best outright; LIMINAL's
cascade keeps 96% of Opus's accuracy for 62% of its cost, and beats GPT-6.1 Sol alone while costing less.
