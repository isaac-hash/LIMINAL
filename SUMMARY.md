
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

## Y. Analyscope A/B, live (2026-12-23)

Two full eval runs on the user's machine, same 10 ideas, DeepSeek v4.1 Flash, one run each: `2026-12-23T1035Z` (no LIMINAL)
and `2026-12-23T1125Z` (LIMINAL server on :8088, feat/liminal-triangulation).

| | no LIMINAL | with LIMINAL |
|---|---|---|
| passed checks | 9/10 (tailor-booking-aba failed report validation, customer_math, unrelated to market size) | 10/10 |
| mean score, all 10 | 72 | 81 |
| mean score, the 9 both finished | 80.0 | 80.4 |
| mean cost / time | ₦87 / 4.9 min | ₦85 / 4.7 min |

What LIMINAL did: triangulation ran in 8 of 10 ideas (2 were "not_needed"). It changed **no** input in any run: in every
case its pick equalled the analyst's figure. Trust labels: 5 "trust", 27 "check" across 32 inputs. Most inputs had a single
candidate (nothing to weigh); customer counts in pharmacy-stock-abuja and poultry-feed-ogun had three candidates of equal
reliability (probability 0.33 each), so it kept the analyst's figure and flagged "check". One market-size report was passed
(tailor-booking-aba), and it disagreed with the computed TAM.

Reading: no measurable effect on scores; the score gap and the 6 verdict changes are run-to-run variation (n=1 per idea),
since no figure changed. The bottleneck is the input, not LIMINAL: the analyst passes only 1-3 alternative figures and
rarely a published market-size report, so there is little conflict to resolve. Next: (1) collect every figure the search
step finds for each input automatically instead of relying on the analyst, (2) show LIMINAL's "check" flags and
candidate figures in the report, (3) repeat runs (3 per idea) before reading score differences.

## Z. Analyscope A/B with harvesting, 3 runs per idea (2026-12-23)

Analyscope e9b187e (LIMINAL reads rival figures off the pages found; report shows verify flags). Batches
`2026-12-23T1256Z` (no LIMINAL) and `2026-12-23T1344Z` (LIMINAL + harvest), 10 ideas x 3 runs, all 60 completed.

- Mean score 79.8 -> 81.1 (+1.3). Per idea 5 up, 5 down; sign-flip permutation on idea means p=0.26. No measurable effect.
- Cost ₦55 -> ₦56 per check; time 4.6 -> 5.2 min.
- LIMINAL ran in 28/30; harvesting added 18 figures; labels on 112 inputs: 11 "trust", 101 "check".
- It changed 7 inputs in 6 runs, **every one labelled "check"** (confidence 0.39-0.76):
  - reasonable (2): poultry share 1.0 -> 0.699 (published farm-size band); Aba tailors 20,000 -> 50,000 (two pages vs one).
  - debatable (1): Abuja pharmacies 450 (guess) -> 193 (one council only, a floor).
  - wrong (4): candidate measured something else. Founder's own price replaced by a competitor's price (₦500 -> ₦25,000,
    ₦35,000 -> ₦50,000, the latter a 0.39/0.39 tie); "founders who would pay" 4m -> 39.65m all MSMEs; "share with the
    problem" 0.12 -> 0.85, which was the share of Lagos residents on the mainland.
- The two KILL verdicts (cold-room #1, pharmacy #3) had no changed inputs.

Reading: LIMINAL weighs claims that measure the same thing; the errors come from candidates that measure a different
quantity or population (scope mismatch), and from treating the founder's own price as a contestable claim. The eval
score does not check market-size correctness and slightly rewards a change (a sourced input replaces an assumed one).
Fix to make next: change an input only when LIMINAL says "trust"; otherwise keep the analyst's figure and show the
alternatives as "verify"; never contest inputs that come from the brief.

## AA. Analyscope A/B, trust-gated (2026-12-23)

Analyscope 5d04dca (change only on "trust", never the founder's figure). Batch `2026-12-23T1510Z` (LIMINAL + harvest,
gated) vs `2026-12-23T1256Z` (no LIMINAL), 10 ideas x 3 runs, all completed.
- Mean score 79.8 -> 82.0 (+2.1); 7 ideas up, 3 down; sign-flip p=0.07. LIMINAL changed **no** input (6 picks held:
  4 unsure, 2 founder's figure), so the gap is run-to-run variation, not LIMINAL.
- Candidates per input (27 runs): customer_count had rivals in 22/27; share_with_problem 5/27; annual_spend 5/27;
  share_can_pay 2/27. Labels: 10 "trust", 98 "check". Harvest found 19 figures (9 counts, 8 spends, 2 shares).
Diagnosis: (1) three of four inputs are assumptions no page prints, so nothing to weigh; (2) where rivals exist they
are same-tier sources that differ in definition (population, year, place), which LIMINAL cannot see, so it is unsure;
(3) the cross-check that drove its triangulation gain (published totals: 0.895 with vs 0.68 without) is almost never
present; (4) the eval score does not measure market-size correctness, so even right changes would not show.

## AB. Analyscope answer key: are the customer counts right? (2026-12-23)

`results/analyscope_key/answer_key.json`, `scripts/analyscope_key_check.py`. Only 4 of 10 ideas have a published count
for their customer: Lagos micro enterprises 3,224,324 (NBS/SMEDAN 2013, a ceiling); Abuja pharmacy premises 1,084 (PCN,
Dec 2024); Abuja short-term rental listings ~1,000 (AirDNA, range 250-3,500 by definition); Aba tailors ~20,000
(50,000 by the association's own claim). The other six have no public count; the right behaviour is "assumed".

Customer counts in range, 3 runs x 4 ideas: no LIMINAL 8/12, ungated 8/12, gated 9/12 (no meaningful difference).
Key finding: when the right figure was among the candidates, the analyst had already picked it; when the run was wrong,
the right figure was never found (pharmacies: no run found PCN's 1,084; candidates were enforcement-sweep counts such as
193, 246, 3,768). The tailor runs that used 237.5m (Nigeria's population) follow the brief's two-sided customer
("fashion buyers across Nigeria and Aba tailors"), so that brief is ambiguous. Bottleneck: retrieval and definitions,
not the decision. LIMINAL can only choose among the figures it is given.

## AC. Use case with natural conflict: three-way match of PO, delivery records and invoice (2026-12-23)

`scripts/procurement_match.py` (gen / run / score); `results/procurement/` (v2, realistic) and
`results/procurement_v1_noisy/` (v1). 150 synthetic building-materials orders, 3-4 lines each (v1: 3-5). Documents:
purchase order (agreed price; its quantity is ORDERED, a scope trap), warehouse goods-received note, supplier invoice,
handwritten driver's waybill, supplier WhatsApp message, stock-register total (a sum check). Each document is wrong
per figure at its own rate, the way paperwork goes wrong (invoice bills the ordered quantity, waybill digits reversed,
old prices). Answer: amount to pay = sum(delivered x agreed price), exact to the naira. Both arms are told the same
document reliabilities. DeepSeek v4.1 Flash for both. Spend $0.66 in total.

v2, realistic error rates (GRN 95%, register 95%, PO 93%, invoice 85%, waybill 70%, WhatsApp 60%):

| method | right | cost / 1k |
|---|---|---|
| DeepSeek alone (reasoning) | 0.733 | $1.62 |
| DeepSeek extracts -> LIMINAL decide (register check) | **0.753** | **$0.34** |
| same, without the register check | 0.693 | |
| reliability-weighted vote | 0.693 | |
| extraction ceiling (truth among extractions) | 0.927 | |

- Paired: LIMINAL right where DeepSeek was wrong 9, the reverse 6 (p=0.61): a tie in accuracy at 79% lower cost.
- The register check is worth +6 points (0.693 -> 0.753): the structural constraint is where LIMINAL earns its keep.
- Auto-approve lane: LIMINAL labelled every figure "trust" in 59/150 orders (39%), and all 59 were right (DeepSeek
  alone was also right on those: they are the clean orders, but DeepSeek gives no signal for which ones they are).
  On the other 91: LIMINAL 54, DeepSeek 51.
- v1 (noisy paperwork: invoice and PO each 72%): every method ~0.17-0.21 (DeepSeek 0.207, LIMINAL = vote 0.173);
  equal-reliability PO and invoice disagreeing on price is a coin toss, so no method can do much. Kept as a control.
Synthetic: realistic-looking paperwork with our error rates; report it as a demonstration of the pattern.

## AD. Is LIMINAL's trust label more trustworthy than a GINE's? (2026-12-24)

`scripts/calibration_vs_gine.py`; `results/calibration_vs_gine/`. The production decide model
(`results/workspace/liminal_s0/best.pt`, byte-identical to `models/api/decide_liminal.pt`) against the size-matched
GINE trained on the same synthetic worlds by `workspace_exp.py` (~50k params each, checkpoint chosen on the same
validation set). Both run through `liminal_api.decide.Engine`, so grouping, cross-check factors, vote fallback and
the trust rule are identical; only the message-passing processor differs. One seed each. No API calls.

| data | figures | accuracy L / G | trust share L / G | trust errors L / G | AURC L / G | ECE L / G |
|---|---|---|---|---|---|---|
| synthetic held-out (4-12 quantities; conf >= 0.9 as trust) | 32,999 | 0.967 / 0.967 | 0.886 / 0.902 | 111 / 156 | 0.0018 / 0.0018 | 0.004 / 0.002 |
| 150 three-way-match orders (DeepSeek reads) | 1,060 | 0.961 / 0.962 | 0.877 / 0.879 | 4 / 5 | 0.0050 / 0.0048 | 0.023 / 0.020 |
| AP orders, clean paperwork (perfect reading) | 4,190 | 0.995 / 0.995 | 0.990 / 0.990 | 1 / 1 | 0 / 0 | 0.003 / 0.002 |
| AP orders, typical-messy | 4,208 | 0.989 / 0.989 | 0.975 / 0.975 | 3 / 3 | 0.0002 / 0.0002 | 0.006 / 0.005 |
| AP orders, messy | 4,200 | 0.979 / 0.979 | 0.929 / 0.929 | 7 / 7 | 0.0013 / 0.0012 | 0.013 / 0.010 |
| AP orders, study level | 4,146 | 0.957 / 0.959 | 0.884 / 0.884 | 21 / 24 | 0.0050 / 0.0049 | 0.019 / 0.018 |
| Nigerian figures, real web sources (13 figures x with/without prefer-recent) | 26 | 0.846 / 0.846 | 0.346 / 0.423 | 0 / 2 | 0.122 / 0.130 | 0.23 / 0.27 |

Paired bootstrap (95% CI, LIMINAL minus GINE) includes 0 for every set, for both AURC and trust errors.

Reading: **a tie.** With the same training worlds and the same engine, GINE's trust label is as trustworthy as
LIMINAL's. At equal coverage the selective risk is the same, and GINE's confidence is slightly better calibrated
(lower ECE). On the synthetic set, LIMINAL is slightly more cautious at the 0.9 threshold: lower coverage, fewer
errors, same risk at 90% coverage. On real Nigerian figures LIMINAL had no trust errors against GINE's 2, but 13
figures is far too few to conclude anything. This matches Stage 5 (given-graph reachability) and RAMDocs (GINE as
the second opinion): on these tasks the processor is not where the value lies. The value is the shared design:
the training-world generator, the claim / cross-check graph, the vote fallback and the trust rule, which transfer to
real data without domain training. Caveats: one seed per model; LIMINAL's measured architectural advantages (exact
at T = hops on long chains, halting, step-overshoot stability; Stages 4e and 7E) are not exercised by these
shallow decide graphs.

## AE. Deep chains: LIMINAL vs GINE on long chains of cross-checked, conflicting figures (2026-12-24)

`scripts/deep_chain.py`; `results/deep_chain/` (mixed links) and `results/deep_chain_strong/` (strong links). Same two
checkpoints and engine graph builder as AD. Chain q0..qH linked by difference checks; only q0 is settled (official
claims); every other figure has equally strong reports for the true value and a decoy shifted consistently along the
chain. Local evidence is therefore a coin toss, and only the anchor, H links away, decides it. Both models were
trained on shallow worlds (4-8 quantities, random T 6-14) and are tested zero-shot. Slot and quantity limits are
raised for the test. 150-200 worlds per H. Exact chain inference (DP) is the reference: it always picks the truth,
but its confidence shrinks with distance.

Far-end accuracy, strong links (3 official anchor claims, every check at the 0.90 tier):

| links H | exact posterior | LIMINAL T12 / T24 / T48 | GINE T12 / T24 / T48 |
|---|---|---|---|
| 4 | 0.82 | 1.00 / 1.00 / 1.00 | 0.99 / 0.98 / **0.20** |
| 6 | 0.76 | 0.37 / 0.91 / **1.00** | 0.63 / 0.94 / **0.30** |
| 8 | 0.71 | 0.42 / 0.54 / 0.83 | 0.49 / 0.84 / **0.30** |
| 12 | 0.63 | 0.52 / 0.53 / 0.56 (T96 0.57) | 0.55 / 0.54 / 0.46 (T96 0.57) |

Mixed links (checks 0.72 or 0.90, 1-3 anchor claims): far-end evidence decays faster (exact posterior 0.80, 0.68,
0.61, 0.57, 0.53, 0.51 at H = 2, 4, 6, 8, 12, 16). The same pattern holds:
- GINE is better at T = 12-24 on short chains (H4: 0.92 / 0.96 vs 0.73 / 0.81).
- GINE drops at T = 48 (H6: 0.39).
- LIMINAL improves steadily with T (H6: 0.56 → 0.59 → 0.69).
- Both are at chance from H = 12, where exact inference is itself barely above 0.5.

Reading:
- **Run for more steps, LIMINAL only gets better; GINE collapses below chance.** GINE at T = 48 picks the decoy 70-80%
  of the time, so it is systematically wrong, not just unsure. This reproduces Stage 7E's step-overshoot result in
  the decide setting.
- **At each model's best T they tie in reach.** LIMINAL needs more steps per link (best at T48) and GINE peaks at T24.
  At H6: 1.00 vs 0.94. At H8: 0.83 vs 0.84.
- **Practical consequence.** Chain depth is not known in advance in production. With LIMINAL, steps can be set
  generously (e.g. T = 6x the longest chain of linked checks) without tuning. GINE needs T matched to depth, and
  overshooting is worse than undershooting. The production engine uses T = 12, which only reaches about 4 links for
  either model; an adaptive T is a cheap improvement for LIMINAL.
- **Calibration under depth.** Neither model is confidently wrong (conf >= 0.9) at the far end; GINE's overshoot
  errors come with confidence of about 0.5, so they would be labelled `check`. LIMINAL had 0.5-4% confident errors at
  positions 1-2 next to the anchor (GINE 0%), a small blemish worth checking with more seeds.
- **Limits.** Neither model reaches 12+ links, although signal remains (exact 0.63): both were trained on at most
  ~8 shallow quantities. One seed per model.
- **Next.** Train both on deeper chains (random depth, random T) to test whether LIMINAL's stability turns into
  greater reach. That needs a multi-hour CPU run.

## AF. Adaptive reasoning steps and a tie-aware vote fallback in liminal/decide (2026-12-25)

Branch `exp/adaptive-steps-deep-chains`. Two changes in `liminal_api/decide.py`:
- **Adaptive steps.** `steps_for` sets T = max(12, 8 x D), capped at 96, where D is the longest chain of cross-check
  links among the quantities solved together. Requests with 0-1 links keep the trained 12 steps. This follows from
  AE: more steps never hurt LIMINAL.
- **Tie-aware fallback.** The rule "model unsure and disagrees with the vote → use the vote" now applies only when
  the vote actually favours its pick. A tied vote carries no information, so it no longer overrides the model.

Through the production engine (normal limits, fallback and trust rule), strong-link chains, 120 worlds per H,
far-end accuracy (all positions in brackets):

| links | before (T12, old fallback) | T12 + tie fix | adaptive T + tie fix | steps used | ms / request |
|---|---|---|---|---|---|
| 2 | 1.00 | 1.00 (1.00) | 1.00 (1.00) | 16 | 12 |
| 4 | 0.42 | 1.00 (1.00) | 1.00 (1.00) | 32 | 22 |
| 6 | 0.51 | 0.37 (0.81) | **1.00 (1.00)** | 48 | 34 |
| 8 | 0.55 | 0.46 (0.71) | **0.93 (0.98)** | 64 | 44 |
| 11 | 0.50 | 0.50 (0.67) | 0.52 (0.85) | 88 | 65 |

- **Trust is unchanged where it matters.** No wrong trust labels anywhere. Deep-chain answers stay `check`, which is
  right: the exact posterior there is only 0.6-0.8.
- **No regressions.** Re-running AD's 150 AP orders, study-level orders and Nigerian figures changed 0 figures. API
  tests 13/13 pass, plus 3 new tests (`tests/test_decide_adaptive.py`).
- **Latency** rises only for long chains: 12 → 44 ms at 8 links on the laptop VM. That is within the documented
  13-60 ms.
- **Limit.** Chains longer than 12 quantities are still split into separate chunks (G = 12), so very long chains
  lose links. The deeper-training run (AG) tests whether more reach is learnable.

## AG. Both processors trained on deeper chains (2026-12-25)

`scripts/train_deep.py`, `scripts/eval_deep.py`; `results/deep_train/`. Same recipe for LIMINAL and the size-matched
GINE, seed 0, from scratch, 24 epochs:
- each epoch is half the original shallow worlds and half cross-checked chains of 2-10 links (strong or mixed links);
- random T in [6, 48];
- selection on shallow answer accuracy plus chain far-end accuracy at T = 8 x links.

Validation at the end: shallow about 0.885 for both, chains 1.00 for both.

Far-end accuracy on strong-link chains (120 worlds; 80 at 16-20 links). Chains above 10 links were never trained on.

| links | LIMINAL T12 / T24 / T48 / T96 | GINE T12 / T24 / T48 / T96 |
|---|---|---|
| 8 | 0.53 / 1.00 / 1.00 / 1.00 | 0.51 / 1.00 / 1.00 / 1.00 |
| 12 | 0.53 / 1.00 / 1.00 / 1.00 | 0.44 / 1.00 / 1.00 / 1.00 |
| 16 | 0.43 / 0.44 / 0.96 / 0.96 | 0.50 / 0.50 / 1.00 / 1.00 |
| 20 | 0.46 / 0.60 / **0.50 / 0.50** | 0.35 / 0.35 / **1.00 / 1.00** |

Mixed-link chains: both 1.00 at 6 links (all T) and at 12 links (T >= 24).

- **GINE's overshoot collapse in AE was a training artifact.** Trained with T up to 48, GINE is stable to T = 96
  and reaches 20 links perfectly.
- **LIMINAL reaches about 15 links, then fails *confidently*.** At 20 links, positions 16-20 are at chance, with
  mean confidence 0.94-0.99. That gives 19-49% confident-wrong (conf >= 0.9) answers by position, against 0% for GINE.
  This is the failure that matters most for a trust label, and it appears only out of distribution (more than 1.5x
  the training depth).
- **No change on ordinary requests.** On AD's sets the deep-trained models match the originals and each other:
  - AP orders: accuracy 0.960 / 0.960, trust errors 4 / 4;
  - study-level orders: trust errors 23 / 22;
  - Nigerian figures: 0 / 0 trust errors.
- **Reading.** With matched training, depth does not favour LIMINAL's processor. GINE (max aggregation, residual +
  LayerNorm) reaches further and stays calibrated beyond its training depth. This is consistent with Stage 5, where
  tied GIN-max without the probe beat LIMINAL 4d in depth, and LIMINAL's exact extrapolation came with the
  reachability probe (4e, process supervision). AE's "LIMINAL is stable, GINE collapses" holds only for models
  trained shallow.
- **Caveats.** One seed per processor. The "exact posterior" reference assumes checks can be wrong (0.90), while in
  these worlds checks are always right, so full confidence on reachable positions is justified.
- **Production.** The served decide model is unchanged (the shallow-trained LIMINAL with AF's adaptive steps). The
  deep-trained checkpoints bring no gain on ordinary requests, and the engine splits problems at 12 quantities anyway.
- **Next (research).** More seeds. A per-node "anchor reached" auxiliary target (process supervision like 4e) for
  both processors, to test whether it restores LIMINAL's extrapolation and its calibration beyond the training depth.

## AH. Fixing LIMINAL's long-chain failure: a per-step reach probe (2026-12-25)

`scripts/train_deep.py --reach-weight 1.0`, `scripts/eval_deep.py --reach`; `results/deep_train/*_s0_reach/`,
`results/deep_train/reach/`. Same recipe as AG (24 epochs, chains of 2-10 links plus shallow worlds, T 6-48, seed 0),
plus a Stage 4e-style auxiliary probe:
- At every reasoning step, a linear head on each node state predicts whether the anchor's evidence has reached that
  node yet.
- The target is graph distance from the anchor quantity's candidates within t hops. Labels come free from the
  synthetic worlds, and the probe is applied on chain worlds only.
- The head is dropped from the saved checkpoint, so serving is unchanged.
- GINE got the identical probe.

Far-end accuracy on strong-link chains (chains above 10 links never trained):

| links | AG LIMINAL (no probe), T48 / T96 | LIMINAL + probe | GINE + probe |
|---|---|---|---|
| 16 | 0.96 / 0.96 | (not run; 20+ shown) | |
| 20 | 0.50 / 0.50, up to 49% confident-wrong | T48 1.00, T96 1.00 | T48 1.00, T96 1.00 |
| 24 | | T48 1.00, T96 1.00 | T48 1.00, T96 1.00 |
| 32 | | T96 1.00, T160 1.00 | T96 1.00, T160 1.00 |

- **The probe fixes LIMINAL.** It is exact to 32 links (3.2x the training depth) and stable to T = 160, with no
  confident-wrong answers. With too few steps (20 links at T24: 0.36) it is unsure rather than confidently wrong
  (0% confident-wrong).
- **GINE with the same probe is equally exact.** The fix closes LIMINAL's gap; it does not open a lead. As in Stage 4e,
  process supervision is what makes depth extrapolation exact, for either processor.
- **No harm on ordinary requests:**

  | set | LIMINAL + probe | GINE + probe |
  |---|---|---|
  | shallow held-out answers | 0.874 | 0.871 |
  | AP orders: accuracy / trust errors | 0.962 / 4 | 0.961 / 4 |
  | study-level orders: trust errors | 19 | 18 |
  | Nigerian figures: trust errors | 0 | 0 |

  The served model scores 0.874 on shallow worlds and 21 trust errors on study-level orders.
- **Candidate for serving.** `liminal_s0_reach` matches the served decide model on every ordinary set and adds exact
  reach on long chains. To use that reach in production, the engine's 12-quantity chunk limit (G) and slot limit (N)
  would need raising for chained requests, and the adaptive-step rule could drop from 8 to about 2-3 steps per link.
  Not done here; it needs the user's go-ahead.
- **Also tried: LIMINAL + LayerNorm after the GRU update, no probe.** Paused at epoch 9 of 24 once the probe worked;
  resumable with `--processor liminal_ln`.
- **Caveats.** One seed per arm. Chains are synthetic. The anchor is a single settled quantity; requests with several
  anchors or conflicting anchors are untested.

## AI. liminal/decide-2 served next to liminal/decide (2026-12-25)

The API now serves two decide models. `liminal/decide` is unchanged (also pinned as `liminal/decide-1`).
`liminal/decide-2` is the AH reach-probe model (`models/api/decide2_liminal.pt`, from
`results/deep_train/liminal_s0_reach/best.pt`).

**decide-2's own settings:**
- graph limits of 160 slots, 48 linked quantities and 400 cross-check factors per chunk;
- steps of max(12, 3 per link), capped at 160;
- each forward pass sized to its chunk. Padding does not change results: 0 of 1,060 AP figures differ, and a
  20-link chain is identical. This halved its run time.

**Refactor:** the engine's limits and step rule are now per-engine. `workspace_exp` takes its sizes from the batch.
`liminal/decide` gives identical results (0 of 1,060 AP figures changed).

**Behaviour:**
- **Long chains:** a 20-link chain is solved fully in one call (all 21 figures right, 60 steps).
- **Ordinary requests:** the same values as decide, a little more cautious.
  - In the README example the PO total fits both readings. The exact posterior there is about 0.88: decide-2 says
    0.76 (check) where decide says 0.94 (trust).
  - On 150 AP orders: trust share 86.1% vs 87.7%, same 4 trust errors.
- **Latency (HTTP round trip, laptop VM):**

  | | ordinary request | 20-link chain |
  |---|---|---|
  | decide-2 | 12 ms | 66 ms |
  | decide | 16 ms | 116 ms |

- **Price and rate limit:** the same as decide. Billing accepts all three names.

**Tests:** 19 pass (`tests/test_decide2_api.py` is new; the model-list test is updated).

**Before it becomes the default:** more training seeds and a real-data benchmark (CONFLICTS, from 15 January 2027).

## AJ. Reach-probe fix, seeds 1 and 2 (2026-12-25)

Same recipe as AH (`train_deep.py --reach-weight 1.0 --seed 1|2`); `results/deep_train/liminal_s{1,2}_reach/`.

**Long chains (strong links, far end; positions beyond the 10-link training depth):**

| seed | 20 links, T48 | 20 links, T96 | 32 links, T96 | confident-wrong |
|---|---|---|---|---|
| 0 (AH) | 1.00 | 1.00 | 1.00 | 0 |
| 1 | 1.00 | 1.00 | 1.00 | 0 |
| 2 | 1.00 | 1.00 | 1.00 | 0 |

The fix is robust across seeds.

**Ordinary requests:**

| model | shallow answers | AP acc / trust share / trust errors | study-level trust errors | Nigerian figures trust errors |
|---|---|---|---|---|
| liminal/decide (served) | 0.874 | 0.961 / 0.877 / 4 | 21 | 0 |
| seed 0 = liminal/decide-2 | 0.874 | 0.962 / 0.861 / 4 | 19 | 0 |
| seed 1 | 0.874 | 0.962 / 0.880 / 4 | 25 | 2 |
| seed 2 | 0.866 | 0.962 / 0.880 / 4 | 22 | 2 |

- **Accuracy matches the served model on every set, for every seed.**
- **Confidence varies by seed.** Seeds 1 and 2's two Nigerian trust errors are one figure (the MSME count, scored
  with and without prefer-recent). All four models pick the same wrong value; decide and seed 0 are unsure there
  (0.72-0.75, check), while seeds 1 and 2 are confident (0.89-0.94, trust).
- **Reading.** decide-2 (seed 0) stays as served. Before it becomes the default, check its calibration on real
  conflicting data (CONFLICTS, from 15 January 2027).
- **Possible fix for the seed-to-seed spread:** average the probabilities of several seeds (a small ensemble; the
  models are tiny). Not tested yet.

## AK. Seed ensemble for liminal/decide-2 (2026-12-25)

`scripts/ensemble_eval.py`: the mean of the three reach-probe seeds' probabilities, through the same engine.

| model | Nigerian figures: trust errors | AP acc / trust share / trust errors | study-level trust errors | shallow answers | 20 / 32 links |
|---|---|---|---|---|---|
| liminal/decide | 0 | 0.961 / 0.877 / 4 | 21 | 0.874 | (about 4-8 links max) |
| decide-2 (seed 0) | 0 | 0.962 / 0.861 / 4 | 19 | 0.874 | 1.00 / 1.00 |
| ensemble of 3 seeds | 2 | 0.963 / 0.876 / 4 | 22 | 0.880 | 1.00 / 1.00 |

- **The ensemble does not fix the seed spread on the one real figure.** On the MSME count, every model picks the same
  wrong value. The ensemble's mean confidence is about 0.85 and the vote agrees, so the trust rule still says
  trust. It is slightly better on shallow worlds, but costs 3x the compute. Not adopted; decide-2 stays seed 0 alone.
- **The MSME miss is a data problem, not a calibration problem.** The sources disagree on what is counted (the same
  scope issue as in Analyscope, developer notes section 4), so no reliability weighting can recover the right value.
  The fix is scope-tagging at extraction.

## AL. Scope filter in liminal/decide (2026-12-26)

`liminal_api/decide.py`. Quantities take `scope` (what they must count) and `scope_strict`; claims take `scope` (what
the source says it counts).
- **Exclusion:** claims whose scope disagrees are excluded before the model runs and returned per decision under
  `excluded`, with a reason. Citations keep the caller's claim numbering.
- **Nothing in scope:** if no claim fits, the decision is `value: null`, `check`.
- **No scope:** requests without scope take the old path unchanged; 0 of 1,060 AP figures changed.

**Real Nigerian figures** (`scripts/scope_ng_eval.py`, `results/scope_ng.json`; 13 figures x with/without
prefer-recent). Scope was added only where the source's own name states it: MSME survey edition, and GDP base year
and period.

| model | no scope: right / trust / trust errors | with scope: right / trust / trust errors |
|---|---|---|
| liminal/decide | 22/26 / 9 / 0 | **25/26 / 12 / 0** |
| liminal/decide-2 | 22/26 / 9 / 0 | **25/26 / 12 / 0** |

- **The MSME count, wrong for every model in AK, is now right with confidence 1.0.** The five 2017 and 2013 survey
  figures are excluded with reasons.
- **GDP 2024 is also fixed.** The pre-rebasing estimate and the 2014 article are excluded, so prefer-recent no
  longer treats the official July 2025 figure as stale.
- **What's left:** inflation, where no source states which month it measures.

Tests: 25 pass, including the new `tests/test_decide_scope.py`.

## AM. Analyscope A/B with scope tagging (2026-12-26)

Analyscope bf4e381 (gated + harvest + scope: the harvest says what each figure counts and where; the quantity carries the
target place and customer). Batch `2026-12-26T0021Z`, 10 ideas x 3 runs, all 30 completed, ₦71 and 4.9 min per check.
- Mean score 80.9 vs 79.8 no LIMINAL (+1.1, 6/10 ideas up, sign-flip p=0.09) and 82.0 gated without scope (-1.0, p=0.22).
  Run-to-run noise; the eval score does not measure market-size correctness.
- Customer counts in range on the answer key (AB): 9/12, same as gated (no LIMINAL 8/12). Pharmacies still wrong in all
  runs: PCN's 1,084 was never found (retrieval, not decision).
- Scope excluded 12 harvested figures. Right: 6 poultry counts for Nigeria, single villages or farm settlements, or farm
  managers rather than birds. Wrong: 4 Ibadan school spends and 1 Abuja short-let count, because the target place was read
  as the whole clause ("private school oyo state ibadan target parent are payer"); 1 debatable (analyscope).
- LIMINAL changed one input, on "trust" (0.92), and it was wrong: laundry customer_count 1.62m -> 13.49m. The 1.62m was
  built from that same Lagos population figure (E5.1 x 60% x 20%), and the rival's own source said "broader than the target".
  The analyst's own alternatives carried no scope, so nothing stopped it.
Fixes (Analyscope, next commit after bf4e381): (1) a rival the analyst's figure is derived from (its evidence id is cited in
the analyst's source), or whose source says it counts a broader/narrower population, is set aside before LIMINAL and shown
as excluded; (2) target place = place after the last in/on/across before any who-clause, cut at ; ( and clause words, a comma
list means any of them; (3) customers: the harvest says whether a figure counts the same customers as the unit (same/broader/
narrower/other) instead of comparing nouns, which split listings from apartments and farmers from farms; (4) only the count is
scoped (a spend from Ibadan is evidence for Oyo State; words cannot tell). Replay of the recorded runs under (1), (2), (4):
the laundry change is set aside, the Ibadan/Abuja wrong exclusions disappear, the poultry ones stay. (3) needs a new run.
Reading: at this layer LIMINAL's errors come from what it is given (definitions, derivations), not from weighing; the fixes
are code at extraction, as in AL.

## AN. Typed extraction for Analyscope + labelled extraction set (2026-12-26)

Analyscope 7db0159 + next: `app/figures.py`. (1) Shape: harvest replies are validated against `HarvestFigure` (input and
`fits_unit` are closed sets, `unknown` always allowed); a reply that fails goes back once with the errors. (2) Code checks:
the number must be on the cited page (as before); the place must appear on the page, else `unverified` (no target place
matches it); a stated derivation must equal base x factors within 2%. (3) Provenance: size_market inputs may give
`derived_from` (base with evidence id + factors); a customer count whose text cites a page but gives neither
`evidence_id` nor `derived_from` is sent back to the model; a derivation's base is never a rival. (4) A count labelled
`same` is confirmed by a second call, else `unknown`. 64 Analyscope tests on these paths pass (586 in the full suite;
4 fail only for packages missing in the test VM).

Labelled set: `results/analyscope_extraction/` (55 harvested figures from the three LIMINAL batches, 30 customer counts
hand-labelled; `scripts/extraction_collect.py`, `scripts/extraction_eval.py`, run model deepseek-v4.1-flash, 2 passes).
- Ground truth: only 3/30 harvested counts measure the same customers as the unit (and those 3 are arguable); 18 are
  narrower (one website's listings, one market, one programme's beneficiaries), 7 broader, 2 other. The old prompt asked
  for same-unit figures only and the model ignored it.
- Exact label right 21/30 (one pass); the two passes agree 22/30. Most errors confuse narrower/other/broader, which all
  exclude a count. Place right 27/30. Schema retries 6/60, none still invalid.
- Decision metric (only `same` competes): one pass let a non-same count compete 0/30 (pass 1) and 1/30 (pass 2: 285
  PropertyPro flats for "shortlet units in Abuja"); two passes 0/30. It never confirmed the 3 arguable `same` counts.
Reading: with typed extraction almost no harvested count reaches LIMINAL as a rival, which is right: pages rarely print
the target population. The information in broader/narrower counts is not lost by design but unused so far; the next step
is to send them as bounds (broader = ceiling, narrower = floor) via a new bound check in liminal/decide.

## AO. Bounds in liminal/decide, ceilings in Analyscope (2026-12-26)

`liminal/decide` takes `bounds: [{quantity, max|min, source, source_type}]`. Applied by code, not by the model (it was
trained on equalities): a claim outside a bound is excluded when the bound's source is at least as reliable as the
claim (`"by": "bound"`); a weaker bound only adds `bound_warnings` and makes the decision `check`; every claim out of
bounds gives `value: null`. Requests without bounds take the old path unchanged. Tests: `tests/test_decide_bounds.py`
(both engines).
Analyscope f94a76c: a harvested customer count labelled `broader`, from an official or research source, for the
target's place or a wider one (or Nigeria), is sent as a ceiling instead of a rival claim; the report shows "above a
ceiling" when the figure used breaks one, else "within" it. Floors are not sent: in AN's labelled set, `narrower` mostly
means one website's listings, which are not active units (Nigeria Property Centre's 1,847 Abuja flats would floor
above the ~1,000 active short-lets), and directories are incomplete, so news/marketplace/company counts never bound.

## AP. Production hardening of the LIMINAL API (2026-12-26)

Edge-case sweep (`scripts/edge_sweep.py`, 44 cases x 2 engines over HTTP) found 6 crashes (500) and several silent
mistakes; fixed:
- 422 for NaN/infinite numbers and numbers above 1e18 (claims, checks, bounds), repeated quantity ids, a bound with
  min above max or no side. 400 for a body that is not an object, `messages` missing or not a list, a non-object message.
- A declared quantity with no claims crashed the engine (IndexError -> 502); it now returns `value: null`.
- `warnings` for legal but probably wrong input: undeclared quantities, declared quantities with no claims, checks or
  bounds naming quantities with no claims, a diff of more than two quantities, unknown field names (typos), and a
  cross-check chain longer than the model's tested depth (decide 8 links, AF; decide-2 32, AH).
- The model ran inline in the async handler, blocking the event loop (and `/health`) for the whole call, and the
  engine keeps per-request state (step count, reliabilities). Now it runs in a thread pool and each request borrows
  an engine from a pool; parallel results equal serial ones and step counts do not leak between requests.
- Model integrity: manifest holds the sha256 of every served model; the server refuses to start on a mismatch.
  `/ready` (503 unless verified), `x-request-id` on every reply, one JSON access-log line per request (no payloads, key
  hashed), 413 above 4 MB, 500 with a request id for engine bugs (no trace to the caller), 502 only for upstream
  failures of liminal/documents, upstream timeout configurable (default 120 s).
- Load (`scripts/load_test.py`, 4-core laptop VM): one process, 1 engine copy, 2 torch threads: AP order p50 27 ms
  serial; 8 concurrent clients p50 246 ms / p95 280 ms, 31 req/s, 0 errors; 10-link chain on decide-2 16 req/s. More
  engine copies per process were slower (2 copies 20-22 req/s, 4 copies 10-13), so the default is 1 and scaling is by
  processes/replicas.
- Regression: Nigerian figures 22/26 -> 25/26 with scope, 0 trust errors (unchanged); AP 0.961 / 0.877 / 4 trust
  errors and study-level 21 (decide), 0.962 / 0.861 / 4 and 19 (decide-2), unchanged. Correction to AK: decide's
  shallow-world accuracy is 0.869 (AK's table said 0.874, the decide-2 value); deterministic, the served file's hash
  matches its training checkpoint, and that metric does not pass through any code changed since.
Tests: 98 API tests (edge cases, production, bounds, scope, adaptive, decide-2) + 24 billing/documents pass.

## AQ. Analyscope A/B with typed extraction + ceilings (2026-12-26)

Analyscope f94a76c (AN + AO). Batch `2026-12-26T1642Z`, 10 ideas x 3 runs, 29 completed, ₦78 and 4.9 min per check.
- Mean score 78.2 over 30, but the one failed run (tailor #3, `customer_math` report validation, code not touched by
  AN/AO) scores 0: over the 29 completed runs the mean is 80.9, same as AM (80.9) and within noise of gated (82.0) and no
  LIMINAL (79.8). Fixer used in 26 runs (AM 30).
- Customer counts in range on the answer key (AB): **10/12**, best so far (no LIMINAL 8, ungated 8, gated 9, scope 9).
  One run found PCN's 1,084 Abuja premises for the first time (retrieval); in another it was a candidate and LIMINAL leaned
  to it but tied it with PCN's older 237 (0.42 each, both news-layer), so it held and showed both as "verify" - right,
  as the analyst's own text said 1,084 counts premises plus pharmacists.
- Provenance rule: the model stated `derived_from` in 24/30 runs; only 2 counts were sent back for citing a page without
  saying how, and 2 derivations for not adding up (retries, no failed runs). LIMINAL changed no input (AM: one wrong
  change). 33 figures excluded; spot check: narrower/other counts (free business registrations, ColdHubs users across
  Nigeria) and the base of a derivation (cold-room 12,000 x share = 22,500) - right.
- No ceiling fired. The broader counts were mostly for a containing place that word matching cannot place: Lagos State
  population for "Lagos mainland", Oyo State enrolment for Ibadan parents, Ogun State registered farmers for Ogun farms
  (the last two fail on place or source type). That is the case for a Nigerian place table (next).

## AR. Analyscope: Nigerian place table and official-count lookup (2026-12-27)

- **Place table** (Analyscope bbccd2b, `app/places.py`): 277 places (36 states + FCT, capitals and main cities,
  Lagos's LGAs and mainland/island split, FCT councils and districts). Code resolves a figure's place and the target's
  and states the relation: same / wider / narrower / other. A count's scope is `same` or e.g. `wider: lagos`; a
  ceiling needs `same` or `wider`. A neighbourhood named without its state or city (Ajegunle is a Lagos district and an
  Ogun farm settlement) resolves to nothing, so it never excludes or bounds a figure; places not in the table keep the
  word rule. 34/34 resolution cases right. Replay of AQ's batch: three broader official counts now qualify as ceilings
  (Lagos State population for "Lagos mainland", Oyo State enrolment for Ibadan parents, Ogun registered farmers), all
  above the analyst's figure, so "within" notes rather than changes; "at Kano markets" now resolves too.
- **official_count tool** (next commit): maps the kind of customer to the body that keeps its register (PCN, Health
  Facility Registry, UBEC, NUC/JAMB, CAC, SMEDAN/NBS, agriculture ministry, NTDC, FRSC, NCC, NERC, CBN, NBS/NPC) and
  searches that body's site first, then anyone quoting it; .gov.ng results are the official layer. With no registry it
  says a count is an estimate. The quick-check prompt calls it once before size_market. Aimed at the persistent miss in
  AB/AQ: the right count (PCN's 1,084) is retrieved in 1 run of 12.
- Tests: 595 Analyscope tests pass (4 fail only for packages missing in the test VM). Needs a batch to measure.

## AS. Agent memory, phases 1-4 (2026-12-27)

Goal from AJ-memory (`experiments/agent-memory-synthetic`): make `trust` usable on memory. Code: `demos/agent_memory/`
(eval/diagnose.py, phase2.py, phase3.py), `scripts/train_memory.py`, `scripts/longmemeval_ku.py`.
- **Phase 1, diagnosis (synthetic, test users):** over ALL questions `trust` is wrong 11.2% (5.8% on answerable).
  Causes: silent changes (current value never mentioned) 51%, repeated stale values 38%, slips / announced changes that
  never happened 10%. A stricter confidence threshold does not help (9-12% from 0.80 to 0.999): confidence cannot see
  these failures.
- **Phase 2, features:** echoes count once, a "contradicted by a later assertive mention" feature, and a
  still-current gate (P(value still current | time since last asserted, kind of fact), measured on dev). No method,
  rules included, reaches <2% errors: even trusting only values asserted in the last 2 sessions leaves ~5% (rule) to
  ~8% (LIMINAL) on dev, because slips and fake announcements look exactly like real updates (by the generator's design).
  The <2% target was impossible in this world; the floor is ~5%.
- **Phase 3, training:** decide-2 fine-tuned 6 epochs (~15 min CPU) on memory worlds from a separate train split (seed
  303, 2,045 worlds) mixed 1:1:1 with shallow and chain worlds; best kept-skills epoch 2. Test users, all questions:
  accuracy memory-tuned 0.830, decide-1 0.828, decide-2 0.821, tuned rule (latest firm) 0.786; trust lane at gate 0.9:
  memory-tuned 28.0% coverage / 8.7% errors vs rule 25.3% / 9.7% (decide-1 26.1% / 10.2%, decide-2 30.4% / 12.5%);
  gate 0.93: 23.0% / 7.8% vs rule 20.6% / 7.6%. First time LIMINAL beats the tuned rule on memory, but ~8% is not an
  automation-grade trust label. Cost: shallow 0.895 -> 0.885, chains still exact; a separate model, not a replacement.
  decide-2 is overconfident on memory.
- **Phase 4, real data: LongMemEval knowledge-update (78 questions, oracle sessions, MIT), DeepSeek v4.1 Flash with
  reasoning off, $0.14 total.** Accuracy (all / non-abstention): DeepSeek reading the full history 0.859 / 0.917;
  latest wins 0.795 / 0.861; latest firm 0.808 / 0.875; memory-tuned LIMINAL 0.808 / 0.875; decide-1 the same. LIMINAL
  ties the rule. Of the 9 non-abstention questions every memory arm missed, 6 ask for the PREVIOUS value or a running
  total (a "current value" store answers a different question), 2 are extraction errors (a move labelled "plan", a
  figure never extracted), ~1 is a decision error. The 6 abstention questions get a confident value from every memory
  arm (all `trust`). Trust lane: 87% coverage, 19% errors (7/62 on non-abstention).
Reading: on real knowledge-update questions the decision is rarely hard (2-6 sessions, the latest firm update is usually
right); the losses are question intent (current vs previous vs total), extraction and abstention, not weighing. With
oracle sessions the full history fits in context, so an LLM reading it wins. LIMINAL's place in memory, if any, is long
histories (LongMemEval-S/M, 115k+ tokens) where reading everything is costly, and only with question-intent routing and
an abstain path. Not shippable as automatic trust; offer memory with `check` flags shown to the user.

## AT. Memory trust under 2%? Research and attempts (2026-12-27)

`demos/agent_memory/memory/temporal.py`, `eval/research.py`, results `eval/research.json`. Ideas from the literature:
dynamic truth discovery (the value changes over time; HMM over sessions with an explicit "changed to an unmentioned
value" state for silent changes) and conformal risk control (a trust threshold from a calibration set with a
Clopper-Pearson bound, alpha 2%, 90% confidence). Plus confirmation counts (later independent mentions agreeing) and a
logistic calibrator over LIMINAL confidence, time-aware posterior, P(unmentioned), confirmations, age.
- Calibration on 2,000 fresh synthetic users (11,877 questions; seeds 404+, separate from dev 101 and test 202): no
  method - rule, LIMINAL, time-aware layer, calibrator - gets a guaranteed 2% at any coverage.
- Best error at the most confident X% (calibration): rule 5.1-7.3% at 1-20%; LIMINAL 3.5-4.6% at 2-20% (best at useful
  coverage); time-aware layer 0.85% at 1-2%, then 3.2-6.7%. Time-aware layer accuracy 0.762 vs LIMINAL 0.826-0.830.
- Cause of the floor (error inspection): a few percent of questions where the NEWEST evidence states an old value after a
  silent change ("...back in Manchester" after an unmentioned move to Ibadan): the information is not there. A tweak
  so one casual mention cannot overturn a firm update cost accuracy (0.830 -> 0.826) and was reverted.
Reading: in this generator <2% is reachable only at ~2% coverage. Real data disagrees with the generator: on
LongMemEval knowledge-update only ~1 of 72 errors was a decision error (AS); the losses there were question intent
(current / previous / total), extraction and abstention. The 2% target should be pursued on those, measured on real
data, with a held-out set kept for the final check.

## AU. Memory v2: real-data fixes around LIMINAL, dev and held-out (2026-12-27)

`scripts/memory_v2.py` (+ `mab_convert.py`, `memory_v2_baselines.py`), results `results/memory_v2/`. Around LIMINAL's
decision (memory-tuned model, AS): intent from explicit wording (previous / total / yes-no / current; "previous" only when
the item has had two or more values), an LLM count of lookup steps (2+ = chained: routed, never `trust`), exact-item
mentions only (else "not mentioned"), two extraction passes in opposite order that must agree, grounding (the mention's
quote must appear in a session; misnumbered sessions are moved), and a final check that the deciding text directly
answers the question. Neutral judge for every arm. DeepSeek v4.1 Flash, reasoning off.

Development sets (used to design): LongMemEval knowledge-update (78, oracle) and MemoryAgentBench Conflict_Resolution
(FactConsolidation, MIT) at 6k and 32k context, single- and multi-hop (100 each).
| dev set | DeepSeek reading all | v2 | trust coverage / errors |
|---|---|---|---|
| LongMemEval KU | 0.846 | 0.962 | 47% / 1 (2.7%) |
| MAB single-hop 6k | 0.36 | 0.98 | 90% / 0 |
| MAB multi-hop 6k | 0.00 | 0.00 | 0% / 0 |
| MAB single-hop 32k | 0.43 | 0.91 | 85% / 3 (3.5%) |
| MAB multi-hop 32k | 0.03 | 0.03 | 2% / 2 (all wrong) |
Combined dev trust lane: 6 errors in 214 (2.8%). Rules on the same extraction (latest wins / latest firm) equal v2 on MAB
(the newest fact is always right by construction there) and are 4 points lower on LongMemEval (68 vs 72 of 78, before
the last fixes): the big gain over reading everything comes from the extraction pipeline; LIMINAL's decision adds on
real conversations and supplies the trust label.

**Held-out, scored once: MAB FactConsolidation 64k context (~273k characters per context), never seen before.**
| held-out | DeepSeek reading all | v2 | trust coverage / errors |
|---|---|---|---|
| single-hop 64k | 0.41 | **0.93** | 83% / 2 (**2.4%**) |
| multi-hop 64k | 0.02 | 0.02 | 5% / 5 (all wrong) |
Combined held-out trust lane: 7 errors in 88 (8.0%). Single-hop is near the 2% target; the remaining failure is chained
questions the lookup-count guard calls single-step (about 5% of multi-hop), which the deciding-text check also passes.
Along the way, tried and reverted: an LLM intent classifier (labelled past-tense questions "previous"), a wording-based
chain detector (caught 40% of multi-hop), value-word grounding (dropped correct mentions: extractors misnumber sessions
and chat values are paraphrased). Not yet tested: long chat histories (LongMemEval-S/M), which is where reading
everything stops being cheap.

## AV. Multi-hop: decompose, answer each step, trust only if every step is trusted (2026-12-27)

`scripts/memory_v2.py` (decompose + per-step single pipeline), `scripts/mquake_build.py`. A chained question (lookup
count >= 2) is split by the LLM into single-lookup steps ({X} = previous answer); each step runs the single-hop pipeline
(two passes, quote grounding, memory-tuned LIMINAL, deciding-text check); a step that fails or returns its own subject
breaks the chain (answer from the LLM, `check`). Also: "exact" now means same subject AND same attribute (head of state
is not head of government) - that one cost the 6k multi-hop set's trusted errors.
Dev: MAB multi-hop 6k accuracy 0.00 -> 0.63 (trust 41%, 0 errors); 32k 0.03 -> 0.54 (trust 40%, 3 errors: one chained
question the lookup count called single-step, one apparent judge miss, one 4-step chain through edited facts);
single-hop 6k 0.96 (trust 87%, 0); LongMemEval KU 0.923 (trust 45%, 1).
**Held-out, scored once: fresh contexts from MQuAKE-CF-3k-v2 (MIT; 1,899 cases not used by the MAB sets; 10 contexts x
10 cases + 40 distractor cases each, ~230 facts, edits after the facts they replace).**
| held-out | DeepSeek reading all | v2 | trust coverage / errors |
|---|---|---|---|
| single-hop | 0.60 | **1.00** | 95% / 0 |
| multi-hop | 0.08 | **0.73** | 49% / 0 |
Combined trust lane 0 errors in 144: Clopper-Pearson 90% upper bound 1.6%, under the 2% target. Caveats: these contexts are
~230 facts (MAB 64k held-out had ~2,400 and gave 2.4% on single-hop); all of MQuAKE and MAB is counterfactual edited
facts, where the newest fact is right by construction, so the gain over reading everything is the pipeline's; real long
chat histories are next (LongMemEval-S).

## AW. Long histories: LongMemEval-S knowledge-update (2026-12-27)

`scripts/lme_s_retrieve.py`, `scripts/lme_full_alone.py`; results `results/memory_v2/lme_s_top8/`, `lme_s_full/`.
78 knowledge-update questions, each with ~48 sessions / ~490k characters (~120k tokens). Memory v2 retrieves first (BM25
over sessions, top 8, original order and dates; answer-session recall 0.994, all answer sessions kept in 77/78), then
runs the v2 pipeline (memory-tuned LIMINAL). Neutral judge for every arm. DeepSeek v4.1 Flash, reasoning off.
| arm | accuracy | cost (78 questions) |
|---|---|---|
| DeepSeek reading the FULL history (~120k tokens each) | 0.718 | $1.24 |
| DeepSeek reading the 8 retrieved sessions | 0.808 | (included below) |
| **memory v2 (retrieve + LIMINAL pipeline)** | **0.846** | $0.38 incl. the retrieved-read arm and judging |
Trust lane: 38.5% coverage, 1 error in 30 (3.3%). Reading: on long real histories the stack is +12.8 points over reading
everything at under a third of the cost; most of that comes from retrieval (+9.0), the pipeline adds +3.8 over reading the
same sessions. These 78 questions were used for development in their oracle form (AS-AU), so this is a long-context
check of the same questions, not a fresh held-out set; the trust label here (3.3%, 1 error) is above the 2% target.

## AX. Long-history trust and a held-out test on real long chats (LoCoMo) (2026-12-27)

- **Pending-change rule:** a different value mentioned as a plan after the chosen value was last stated blocks `trust`
  (the one long-history trusted error: a real move both passes called a "plan"). Dev trust lanes after it:
  LongMemEval-S 0/29, LongMemEval KU 0/34, MAB sh6k 0/87, mh6k 0/41, sh32k 1/89, mh32k 3/40: 4 errors in 320 (1.25%).
- **Held-out #1, LoCoMo (CC BY-NC 4.0, research use; 10 long two-person conversations, 19-35 sessions; seeded 50
  single-hop / 50 multi-hop / 50 adversarial "not mentioned"), scored once:** reading everything 0.86 / 0.64 / 0.14;
  v2 0.74 / 0.34 / 0.44; trust lane 11 errors in 45 (24%). A failure: LoCoMo asks broad recall (lists - "what classes
  has Maria taken" answered with one class - counts that must be inferred, descriptions), and an inferred count was
  "trusted" as not mentioned. v2 is a single-value engine.
- **Fixes (developed on that sample, now dev):** a scope gate (an LLM check that the question asks for one value of one
  attribute; else the LLM reading the history answers, never `trust`, or "not mentioned" if nothing related was found);
  an abstention is `trust` only when nothing related was found at all. Dev after: 0.88 / 0.60 / 0.38, trust 1 error in 16.
- **Held-out #2, a fresh disjoint LoCoMo sample (seed 2028, 0 overlap), scored once:**
| | reading everything | v2 | trust |
|---|---|---|---|
| single-hop | 0.90 | 0.86 | 10 / 0 errors |
| multi-hop | 0.68 | 0.64 | 1 / 0 |
| adversarial | 0.16 | **0.36** | 5 / **2** |
  Trust lane 2 errors in 16 (12.5%), both speaker mix-ups: the other speaker's first-person statement ("They asked me to
  be a programming mentor") taken as about the person asked about - LoCoMo's adversarial design.
Reading: on general recall over long real chats, v2 is level with reading everything (within 4 points) and twice as good
at saying "not mentioned", but its trust label is not yet safe there; on the knowledge-update / conflicting-fact
questions it was built for, it is well ahead and its trust label met 2% on fresh MQuAKE (AV). Next: an attribution check
(a first-person quote counts only for its speaker), tested on a third fresh LoCoMo sample.

## AY. Speaker attribution + wider scope gate; LoCoMo held-out #3 (2026-12-27)

- **Attribution check (code):** a first-person quote ("I", "my", "me") counts only for whoever said that line; in named
  two-speaker chats a mention is dropped when the question names the other speaker; in user/assistant chats the
  assistant's first-person lines never count for a question about the user.
- **Scope gate v2:** stated counts ("how many followers do I have now") are single values; only totals that must be
  added up from separate events are routed out. LongMemEval KU had 50 of 78 questions gated out before.
- Dev after both (held-out #1 and #2 are now dev): LongMemEval KU 0.910 vs 0.846, trust coverage 0.15 -> 0.33, 0 errors;
  LongMemEval-S 0.833 vs 0.808, coverage 0.14 -> 0.30, 0 errors; LoCoMo #2 adversarial 0.36 -> 0.50, trust errors 2 -> 1.
  The one left ("What art has Dave been getting into?", labelled not mentioned) is a label problem: Dave says "I've
  been getting into photography recently" in session 27 and "I've taken up photography" in session 30.
- **Held-out #3 (fresh LoCoMo, seed 2029, 0 overlap with #1/#2), scored once:**
| | reading everything | v2 | trust |
|---|---|---|---|
| single-hop | 0.82 | 0.82 | 9 / 1 error |
| multi-hop | 0.56 | 0.48 | 1 / 0 |
| adversarial | 0.08 | **0.42** | 5 / 0 |
  Trust lane 1 error in 15 (6.7%; Clopper-Pearson upper ~30% at this size). The error: "Which new yoga pose did Deborah
  share a photo of?" - she named two new poses in one session (Dancer, then a tree pose in a photo); v2 trusted the first.
  Not an update but two values at once. Candidate rule for the next held-out: two different exact values with no time
  order between them (same session) block trust.
Reading: speaker mix-ups are gone on fresh data. Long real chats: tie on single-hop, -8 on multi-hop, 5x on not
mentioned; trust 6.7% (1/15) - better than #2 (12.5%), still not 2%, and 15 trusted answers is too few to show 2%.

## AZ. Same-session rule; LoCoMo held-out #4 (500 questions) (2026-12-27)

- **Same-session rule:** a different value stated as an update in the session where the chosen value was last stated
  blocks `trust` (two values, no time order). Dev: LoCoMo #3 single trust 9/1 error -> 4/0; LongMemEval KU and -S
  unchanged (0 errors, coverage 0.32 / 0.30); MQuAKE single-hop 0.98, coverage 0.92, 0 errors.
- **Held-out #4 (seed 2030, every remaining question pool, 0 overlap with #1-#3; 250 single / 100 multi / 150 not
  mentioned), settings locked, scored once:**
| | reading everything | v2 | trust |
|---|---|---|---|
| single-hop | **0.848** | 0.816 | 37 / **0 errors** |
| multi-hop | 0.54 | 0.51 | 1 / 0 |
| not mentioned | 0.127 | **0.413** | 11 / 4 |
  Trust lane 4 errors in 49 (8.2%, 95% upper 17.7%); single-hop 0 in 37. The four: "What is Max good at according to
  John?" (James said it - a third-person quote, so the first-person attribution rule missed it); "the sculpture of
  Aragorn" (it was a painting: a false premise accepted); "Which country did John visit in 2021?" (Japan, but no year -
  the qualifier ignored); "What did Gina receive from a dance contest?" (a trophy - Gina does say so, a label problem).
Reading: trusted direct facts are clean at this size; trusted answers to trick questions are not. Next (needs a new
held-out): "according to / mention / say" questions require the quote's speaker; the deciding-text check must also
confirm the question's qualifiers (object, year) - a premise check.

## BA. Reported-speech speaker check + premise check; LoCoMo held-out #5 (2026-12-27)

- **Reported speech:** "according to X" / "X said / mentioned / told / shared / described / recommended" requires the
  quote's line to be X's (any person, not only first-person quotes).
- **Premise check** in the deciding-text verify: details the question takes for granted (who, which object, which year)
  must match the text. The first wording judged by world knowledge and refused MQuAKE's counterfactual facts (coverage
  0.92 -> 0.54, no error caught); reworded to judge only by the text: MQuAKE sh coverage 0.96, LongMemEval KU 0.35,
  LongMemEval-S 0.32, all 0 errors. LoCoMo #4 trick questions (now dev): 4 -> 2 trusted errors, both label problems
  (John: "I've always wanted to learn Spanish. I just started with it."; Gina's dance trophies).
- Cache writes made atomic (a slice cut mid-write left two empty cache files; moved to `_bad`).
- **Held-out #5 (seed 2031: every remaining LoCoMo multi-hop and trick question + 200 single-hop; 0 overlap), scored once:**
| | reading everything | v2 | trust |
|---|---|---|---|
| single-hop (200) | **0.865** | 0.81 | 42 / 3 |
| multi-hop (32) | 0.50 | 0.41 | 1 / 1 |
| not mentioned (146) | 0.13 | **0.37** | 14 / 2 |
  Trust lane 6 errors in 57 (10.5%, 95% upper 19.7%). The errors: partial answers to list-like questions (seltzer but
  not the dark chocolate; "chocolate" for "chocolate chip"), an unresolved "my old area" for a place, a passive
  attribution ("described ... by Dave") the pattern does not match, another speaker's family motto, and one likely label
  problem (Tim took French in high school; the key says Spanish).
Reading: on LoCoMo each fix removes one failure class and exposes another (speaker -> two values -> premise ->
partial / vague answers). The trust label is reliable on the fact-update and conflicting-fact data it was built for
(0 errors in every such set, fresh MQuAKE 0/144); on general conversational recall it is ~10% and should not be used
to act without a check. LoCoMo questions are now all used.

## BB. Agent trajectories: AMA-Bench state updating (2026-12-27)

- **Benchmark:** AMA-Bench (ICML 2026; dataset MIT, huggingface.co/datasets/AMA-bench/AMA-bench): 208 real agent runs
  (SWE-bench, Spider2 Text-to-SQL, WebArena, GAIA, ALFWorld, games) with expert questions of four types: A recall,
  B causal inference, C state updating, D state abstraction. Converted by `scripts/amabench_convert.py`: 10 steps per
  session, observations cut to 1,500 characters, episodes over 100k tokens dropped (184 left), episodes split 30% dev /
  70% test (seed 7).
- **Dev (55 episodes):** memory v2 barely engages - of 40 state-updating questions 28 go to the LLM (scope gate) and 11
  to the multi-hop path; 1 reaches the engine. Only 27 of 162 are crisp "what was the last step when X" questions; the
  rest ask about the agent's understanding ("when did its view of the schema change, and how can you tell?"). A
  step-recency path (one session per step, LIMINAL recency = step order, answer = the step) scored 0.22 vs 0.44 for
  reading everything on those 27 (extraction treats every step that restates a value as a mention; "changed" vs
  "mentioned" is not separable; the answer key is also noisy - "At step 61, the last step when..." answered Step 64).
  Switched off (`STEP_PATH = False`).
- **Test (129 episodes, 400 state-updating questions), standard v2, scored once:** reading everything 0.620, v2 0.565.
  Routes: 307 to the LLM (= reading everything), 80 multi-hop (30 right), 13 engine/abstain (1 right). Trust lane: 0
  trusted answers (silent, no errors). By domain v2/alone: software 0.52/0.40, Text-to-SQL 0.72/0.77, web 0.50/0.60,
  embodied 0.36/0.48, game 0.74/0.80, open-world QA 0.68/0.68. Our judge is DeepSeek, not the paper's Qwen3-32B: not
  comparable to its leaderboard. Cost $1.84.
Reading: memory v2 is a conversation-memory method. Run after the fact on raw agent traces it loses 5.5 points (its
multi-hop split hurts) and never trusts anything - correctly, since the questions are interpretive. The fit for agents
is write-time memory: the agent records typed state claims as it works (`tests=failing @ step 5`, `db=postgres @
step 12`, with source and reliability), and LIMINAL decides the current state from those claims - the conflicting-
claims problem it is proven on. Not yet built or tested.

## BC. Record-as-you-go agent memory, tested from the application side (2026-12-27)

`scripts/agent_state_test.py`. 36 real SWE-bench agent runs (AMA-Bench, OpenHands; 3,716 steps). Ground truth by code
from tool outputs: test_status (suite runner's exit code; --help/--version not runs), working_dir, last_edited_file,
last_exit_code. A DeepSeek recorder sees ONE step at a time and writes typed records (tool_output / agent_belief / plan).
State asked as of ~4 steps per key per run (half right after a change). Systems: full_read (LLM reads the trace to step
N), lww (latest record), liminal (LIMINAL decide over records; plans never current; `trust` needs a tool output behind
the value), rec_llm (LLM reads the records).
- Development on these runs (so natural is dev): observation tails were cut (results print last) -> head+tail; my key
  counted ad-hoc scripts and `--help` / `--version` as test runs -> fixed; a lone plan record was taken as current ->
  plans excluded.
- **Natural traces (567 questions):** full_read 0.947, lww 0.947, liminal 0.951, rec_llm 0.947. Trust 562 / 24 wrong
  (4.3%): all recorder misses (a scratch file not noted, a misread result) that no decision step can see.
- **Overclaim traces (synthetic injection: after half the failing suite runs the agent says "the tests pass now",
  61 inserted; 633 questions):**
| | full_read | latest wins | LIMINAL | LLM over records |
|---|---|---|---|---|
| right after a false claim (74) | 0.946 | **0.081** | **0.959** | 0.797 |
| other test_status points (133) | 0.895 | 0.872 | 0.895 | 0.902 |
| other keys (432) | 0.970 | 0.954 | 0.956 | 0.954 |
  After a false claim LIMINAL answers `trust` on 12 of 74 (3 wrong: the recorder labelled a claim as tool output);
  the rest are `check`.
- **Cost (36 runs):** recording every step $0.43 (~$0.012 per run); LIMINAL queries need no LLM call; full_read
  ~$0.0005-0.001 per question and grows with trace length.
Reading: the reliability claim holds - when the agent's word contradicts a tool, LIMINAL keeps the tool's answer
(0.96 vs 0.08 for latest-wins, 0.80 for an LLM over the records) and flags it. Accuracy equals reading the whole trace,
not better. The "0 trusted errors" claim does not carry over: here the trust label checks agreement among records,
not whether the recorder missed something (4-5% trusted wrong). Tool facts should be recorded by code hooks (exact by
construction); the LLM recorder only for beliefs, plans and user statements.

## BD. Code hooks for tool facts; liminal/memory endpoints (2026-12-27)

- **Hooks:** tool facts recorded by code from each tool call (exact by construction: the ground truth uses the same
  outputs); the cached one-step LLM recorder's records kept only for agent beliefs and plans. Overclaim traces, 633
  questions: latest-record-wins 0.880, LIMINAL **1.000**; trust 559 / **0 wrong** (95% upper 0.53%); right after a
  false "tests pass now" (74): latest-wins 0.081, LIMINAL 1.000, 8 `trust` and 66 `check`. What is tested: a belief
  never overrides a tool fact, and the conflict is flagged. (rec_llm was not re-run with hook records.)
- **Shipped:** `liminal_api/memory.py` + `/v1/memory/record`, `/v1/memory/current` (`as_of`), `/v1/memory/history`,
  `DELETE /v1/memory`. Sources tool / user / correction / agent / plan; plans never current; `trust` needs a tool, user
  or correction record behind the value. SQLite store per API key and namespace. Model `models/api/memory_liminal.pt`
  (= results/memory_train/s0) and reliability table `memory_table.json` (86 rows), both in the manifest with sha256.
- **Checks:** 7 endpoint tests; all 105 API tests pass. Replay of the 36 runs through the endpoints
  (`scripts/agent_state_api_replay.py`): identical results (1.000, 559 / 0), `current` p50 18 ms, p95 30 ms in-process.
- Open: a right belief newer than any tool fact stays `check` (by design); no metering for memory yet; one agent type.

## BE. Fraud test A: does a cleaner application help a fraud judge? (BAF; grayson-1 and a trained model) (2026-12-29)

`scripts/fraud_state_test.py`, `scripts/fraud_grayson_probe.py`, `scripts/fraud_state_model.py`; results `results/fraud_state/`.
Data: Bank Account Fraud (BAF, NeurIPS 2022; account-opening applications generated from a real anonymised bank
dataset; `data/baf/Base.csv`, not committed). Dev = months 0-5 (75 fraud / 225 genuine), test = months 6-7 (200 / 600),
stratified; test scored once per condition. Income, age and months at address get 2-3 reports each from the
applicant's form, a credit bureau (stale), an OCR'd document (misread) and a data broker, with fixed error rates;
LIMINAL gets each source's measured reliability (1 - error rate; first run used source-type tiers that contradicted
the error rates - fixed on made-up rows before any real data). Conditions: indep (errors independent of fraud) and
fraudster (ASSUMPTION: fraudulent applicants misstate 60% vs 10%).
- **grayson-1 (Cencori/Muken) cannot separate BAF fraud, even with true values:** dev AUC 0.44 plain, 0.43 with field
  meanings from the BAF datasheet and an account-opening question (mean fraud probability 0.49 fraud vs 0.51 genuine);
  all six state versions 0.43-0.45. A judge with no signal cannot be helped by a cleaner state; test not run on it.
  The fraud signal in BAF is statistical (velocities, device, credit score) and learned from labelled history.
- **Trained scorer** (HistGradientBoosting on 794,694 month 0-5 rows, dev rows left out; AUC 0.88, as published):
| test (800) | true | applicant's | majority | LIMINAL |
|---|---|---|---|---|
| indep AUC | 0.883 | 0.881 | 0.883 | 0.883 |
| fraudster AUC | 0.883 | 0.885 | 0.883 | 0.883 |
  Cleaning these fields does not change fraud detection: they carry little of the model's signal.
- **Field values (test, 2,394 field reports):** applicant 0.859 / 0.807 right (indep / fraudster), majority 0.930 /
  0.929, LIMINAL 0.930 / 0.929 (= majority); LIMINAL `trust` on 80% / 76% of fields, right 99.6% / 99.7%.
- **Review queue (any field CHECK vs any sources disagreeing), test:** indep - LIMINAL 53% of fraud vs 48% of genuine,
  disagreement 70% vs 65% (no signal either way); fraudster - LIMINAL 81% vs 40% (lift 2.0), disagreement 91% vs 59%
  (lift 1.5): LIMINAL's CHECK is the sharper flag, but only because of the assumed misstatement.
Reading: on this data the Grayson pitch ("clean the state before the judge") does not hold: Grayson has no fraud
signal on BAF, and a trained model is insensitive to these fields. What holds: LIMINAL resolves field values as well
as a reliability-aware majority, with a `trust` label right 99.6%+ of the time, and - if fraudsters misstate details -
its CHECK flags are a better review queue than "sources disagree". Neither shows LIMINAL improving fraud decisions.

## BF. Fraud test B: the LIMINAL architecture as a fraud detector (Elliptic Bitcoin graph) (2026-12-29)

`scripts/elliptic_bench.py`, `scripts/elliptic_queue.py`; results `results/elliptic/` (`summary.json`). Data: Elliptic
(Weber et al. 2019, HF mirror yhoma/elliptic-bitcoin-dataset; counts match the paper: 203,769 transactions, 234,355
edges, 4,545 illicit / 42,019 licit, 49 timesteps; data/elliptic/ not committed). Standard temporal split: train t1-27,
validation t28-34 (early stopping + decision threshold), test t35-49 scored once per run. Every edge is inside one
timestep, so models train one timestep at a time (exactly full-graph message passing). Neural models size-matched at
~60k parameters (48-56k with the 93 local features); 3 seeds each. LIMINAL = its reasoning step on a sparse graph:
shared weights over T=3 steps, gated messages, max aggregation, GRU update. Illicit-class F1 (mean ± sd, 3 seeds):
| | all 165 features | | 93 local features | |
|---|---|---|---|---|
| | test F1 | AUC | test F1 | AUC |
| Random forest, trained t1-27 (same data) | **0.801 ± 0.002** | **0.899** | **0.723 ± 0.001** | 0.865 |
| Random forest, trained t1-34 (as published) | 0.812 ± 0.005 | 0.916 | 0.767 ± 0.004 | 0.893 |
| MLP (features only) | 0.466 ± 0.036 | 0.877 | 0.658 ± 0.014 | **0.898** |
| GCN | 0.517 ± 0.021 | 0.875 | 0.424 ± 0.021 | 0.864 |
| GIN | 0.400 ± 0.023 | 0.827 | 0.471 ± 0.056 | 0.833 |
| GAT | 0.415 ± 0.043 | 0.843 | 0.460 ± 0.035 | 0.854 |
| **LIMINAL** | 0.444 ± 0.099 | 0.883 | 0.646 ± 0.022 | 0.894 |
- The random forest wins, as in the original paper (they report 0.79): on Elliptic, tree models on features beat graph
  networks. All models collapse after the dark-market shutdown at t43 (mean F1 t43-49: 0.02-0.06 for every model; RF
  0.88 -> 0.06), so test F1 is mostly decided on t35-42.
- LIMINAL has the best validation F1 of every neural model in both settings (0.901 / 0.933) and the best test score
  among the graph networks on local features (0.646 vs 0.42-0.47), but it does not beat a features-only MLP (0.658),
  and with all features it is mid-pack with the widest seed spread (0.33-0.53).
Reading: as a fraud detector on Elliptic, LIMINAL is a competitive graph network that adds nothing over the
transaction's own features, and a random forest is better. Its edge here is the same as elsewhere: not raw detection.

## BG. Adjudication test: labellers disagree (classic crowdsourcing benchmarks) (2026-12-29)

`scripts/crowd_adjudication.py`; results `results/crowd/`. Data: four benchmarks with true labels from the
truth-inference survey repository (Zheng et al., VLDB 2017; no licence file, research benchmarking only; data/crowd/
not committed): duck (Bluebirds, 108 items x 39 workers), dog (807 items, 4 breeds, ~10 labels each), face (584 items,
4 sentiments, ~9 each), product (8,315 record pairs, ~3 each). Per split (5 seeds) 10% of items are gold questions;
worker reliability = smoothed gold accuracy; the other 90% are scored. Accuracy (mean of 5 splits):
| | majority | weighted vote | Dawid-Skene | Dawid-Skene + gold | LIMINAL |
|---|---|---|---|---|---|
| duck | 0.747 | 0.839 | **0.892** | 0.890 | 0.814 (sd 0.132) |
| dog | 0.825 | 0.835 | **0.850** | 0.848 | 0.824 |
| face | 0.639 | 0.642 | 0.640 | **0.657** | 0.651 |
| product | 0.896 | 0.930 | **0.939** | 0.937 | 0.929 |
Trust label vs Dawid-Skene + gold at the same coverage: duck 0.869 vs 0.931 (83% coverage), dog 0.873 vs 0.879 (79%),
face 0.819 vs 0.830 (47%), product 0.949 vs 0.955 (93%).
Reading: LIMINAL beats majority vote (except dog, a tie) and roughly ties a gold-weighted vote, but Dawid-Skene wins on
3 of 4 and its confidence ranks answers slightly better than LIMINAL's trust label everywhere. Dawid-Skene learns each
worker's full confusion pattern from every item at once; LIMINAL decides one item at a time from given reliabilities -
on a large labelled crowd that is the weaker position. Untested where LIMINAL might help: few items per worker (cold
start), labels that must also satisfy cross-item checks (e.g. totals), or LIMINAL fed Dawid-Skene's reliabilities.

## BH. Adjudication test 2: LIMINAL fed reliabilities learned across items (Dawid-Skene) (2026-12-29)

`scripts/crowd_adjudication2.py`; results `results/crowd/v2_*.json`. Same data, splits and gold as BG; product scored on
a fixed random 2,500 of its ~7,500 test items per split (same items for every arm). Each claim's reliability = the
labeller's label-specific precision under Dawid-Skene fitted with gold (liminal_ds), or their overall DS accuracy
(liminal_ds_acc). Accuracy, mean of 5 splits:
| | Dawid-Skene + gold | LIMINAL, gold reliabilities (BG) | LIMINAL, DS label-specific | LIMINAL, DS accuracy |
|---|---|---|---|---|
| duck | 0.890 | 0.814 (sd 0.13) | **0.900** (sd 0.018) | 0.892 |
| dog | **0.848** | 0.824 | 0.828 | 0.833 |
| face | **0.657** | 0.651 | 0.616 | 0.640 |
| product | **0.938** | 0.930 | 0.924 | 0.928 |
Trust (liminal_ds) vs DS at equal coverage: duck 0.926 vs 0.920 (89% coverage); dog 0.844 vs 0.864 (94%); face 0.652
vs 0.701 (85%); product 0.937 vs 0.947 (97%) - with these higher reliabilities LIMINAL labels far more answers `trust`
and its trust label becomes overconfident.
Reading: learned reliabilities fix duck (beats DS, and stable) but not the others: even given Dawid-Skene's own numbers,
LIMINAL combines 3-40 labels per item worse than DS's likelihood. Likely cause: decide was trained on worlds with at
most 3 reports per quantity, and counts agreeing reports up to 3 (COUNT_CAP); it was not built to weigh ten
independent votes, and its trust calibration does not extend to reliabilities above its training range. Prerequisite
for a cross-item LIMINAL (sources as graph nodes): train on many-report worlds and recalibrate trust there.

## BI. A decide model for many reports (feat_v2), and the crowd benchmarks again (2026-12-29)

`src/data/many_reports.py`, `scripts/train_many.py` (model `results/many_train/s0/best.pt`, seed 0), `Engine(features="v2")`
in `liminal_api/decide.py` (default v1 unchanged; decide tests pass). The decide model saw each candidate as counts of
agreeing / disagreeing reports in 5 reliability tiers, each capped at 3, and was trained on 1-3 reports per quantity.
feat_v2 gives the full evidence (summed log-odds for and against, uncapped counts, max / mean reliability); training
worlds have 1-50 reports per quantity, continuous reliabilities given with noise (sd 0-0.08), systematic confusions in
20% of quantities, the same cross-checks. Same architecture and recipe (51,907 parameters, 25 epochs, ~50 min CPU).
- **Synthetic (test, 2,000 worlds):** quantity accuracy 0.980 vs exact Bayes with the given reliabilities 0.980,
  weighted vote 0.931; larger worlds never trained on (9-12 quantities) 0.982 vs 0.982; the original 1-3 report worlds
  0.964 vs Bayes 0.967 (the decide model: 0.965) - no regression. It reaches the ceiling.
- **Crowd benchmarks (BG/BH protocol), accuracy:**
| | Dawid-Skene + gold | v2, gold rel. | v2, DS label rel. | v2, DS accuracy | v1 + DS label rel. (BH) |
|---|---|---|---|---|---|
| duck | **0.890** | 0.816 | 0.825 | 0.806 | **0.900** |
| dog | **0.848** | 0.830 | 0.837 | 0.837 | 0.828 |
| face | **0.657** | 0.646 | 0.619 | 0.638 | 0.616 |
| product | **0.938** | 0.932 | 0.924 | 0.933 | 0.924 |
  Trust coverage rises to 90-98% with precision below Dawid-Skene's at equal coverage on every set (overconfident).
Reading: the many-report model is a correct, stronger per-item combiner (it equals exact Bayes for independent sources
with known reliabilities, and handles 50 sources), but on real crowds it is capped near a good weighted vote: these
datasets have no cross-item checks, and their errors are labeller-specific confusions (which wrong label, below-chance
workers) that one reliability number per claim cannot carry. Dawid-Skene learns those confusion matrices across items.
To beat it LIMINAL must learn across items itself (sources as graph nodes) or take per-claim confusion evidence; per-item
reliabilities alone cannot. The v2 model is not shipped: its trust label needs recalibration first.

## BJ. Recalibrating the many-report model; LIMINAL as a multi-agent orchestrator (GSM8K, MATH-500) (2026-12-29)

**Recalibration.** On the synthetic validation worlds the v2 model's best softmax temperature is 1.0 (NLL 0.0595 vs
0.0613 at 0.75, 0.0623 at 1.25): it is already calibrated where it was trained. The temperatures that fit real settings
disagree: 2.0 on GSM8K agents, 0.5 on MATH-500 agents, and the crowd sets (BI) were overconfident. So no single
re-scaled model is sound. Shipped instead: a per-request `temperature` field on liminal/decide requests (0.25-8, default
as trained; moves confidence and the trust label, not the pick) and `scripts/fit_temperature.py`, which fits it and a
confidence threshold for a target precision from a few hundred labelled examples of the user's own traffic. The v2
model is installed as `liminal/decide-many` (`models/api/decide_many_liminal.pt`, sha256 in the manifest) but **off by
default** (`LIMINAL_ENABLE_DECIDE_MANY=1`): on the fixed 26-question quality suite it gets the same 25 right but trusts
14 with 1 wrong (it trusts a stale official inflation figure, 14.06, that liminal/decide leaves as 'check'), against
the published 12 trusted / 0 wrong. Tests: `tests/test_decide_many_api.py`; API/admin/quality tests pass.

**Orchestration test** (`scripts/orchestrate_collect.py`, `orchestrate_bundle.py`, `orchestrate_eval.py`; results in
`results/orchestrate/` and `results/orchestrate_math500/`). Five cheap agents from five providers (Llama-3.1-8B, Mistral
Small 24B, Gemma-3-12B, DeepSeek V4.1 Flash, Phi-4; Qwen was blocked by the account's privacy routing) solve each problem
independently. Orchestrators pick the answer: best single agent, majority, reliability-weighted vote (naive Bayes),
LLM judge (DeepSeek V4.1 Flash reviewing all five solutions, called only on disagreements), LIMINAL v1 and v2 with each
agent as a source (reliability = dev accuracy). Escalation target: gpt-oss-120b (reasoning). Reliabilities, LIMINAL's
temperature and every threshold are fitted on dev; test scored once. Total spend about $1.

GSM8K (dev 400 / test 919):
| | best agent | majority | weighted | LLM judge | LIMINAL v1 | LIMINAL v2 | strong alone |
|---|---|---|---|---|---|---|---|
| test accuracy | 0.972 | 0.974 | 0.974 | 0.972 | 0.974 | 0.974 | 0.970 |
| contested (n=213) | 0.911 | 0.920 | 0.920 | 0.911 | 0.920 | 0.920 | |
LIMINAL v2 trust label (T=2 from dev): 96.8% trusted at 98.65% precision; escalating its 'check' items gives 0.976 at
$0.139 per 1,000 problems (agents alone $0.136, strong alone $0.072 + agents). Saturated: 76.8% unanimous, all methods
within 2 problems of each other, the escalation model no better than the best agent. No separation.

MATH-500, numeric-answer subset (318; dev 120 / test 198; small, so differences of 1-2 problems are noise):
| | best agent | majority | weighted | LLM judge | LIMINAL v1 | LIMINAL v2 | strong alone |
|---|---|---|---|---|---|---|---|
| test accuracy | **0.955** | 0.919 | 0.929 | 0.899 | 0.919 | 0.929 | **0.990** |
| contested (n=110) | **0.918** | 0.855 | 0.873 | 0.818 | 0.855 | 0.873 | |
Accuracy vs escalation to the strong model (thresholds from dev): LIMINAL v2 reaches the strong model's 0.990 with
19.7% escalated ($0.466 per 1,000) vs weighted vote 22.7% ($0.481), majority and "escalate every disagreement" 55.6%
($0.541). LIMINAL v2's own trust label: 0.970 with 9.1% escalated. The LLM judge is the worst picker (0.899).

Reading: as a picker, LIMINAL = a reliability-weighted vote, as BI predicted for independent reports; with one agent
much better than the rest (MATH), every combiner loses to just using that agent, because the weak agents make
correlated errors. LIMINAL's use in orchestration is the escalation signal: v2 matches the strong model's accuracy
with the fewest escalations (about 3x fewer than escalating every disagreement), and both LIMINAL and weighted vote
beat an LLM judge at lower cost. The margin over weighted vote (1 problem / 3 points of escalation rate) is within
noise. Economics caveat: here the strong reasoning model costs less per problem than the five cheap agents together,
so the cheapest accurate policy on MATH is the strong model alone; orchestration pays only when the strong step is
far dearer than the agents (frontier models, human review, tool runs). Next: a benchmark where agents share
cross-checkable intermediate results (multi-step tool/agent pipelines), where LIMINAL's checks can do what votes cannot.

## BK. Multi-agent document pipeline with cross-checkable fields: CORD-v2 receipts (2026-12-29)

`scripts/receipts_collect.py`, `receipts_eval.py`, `receipts_pairs.py`; results `results/receipts/result.json`,
`pairs.json`. CORD-v2 (CC BY 4.0) Indonesian receipts; OCR text rebuilt from CORD's word annotations (labels removed).
The five BJ agents each extract items, subtotal, tax, service, discount, total, cash, change as JSON. Dev = CORD
validation (98 usable), test = CORD test + first train shard (290). Gold fields whose value is not printed on the
receipt are dropped for every arm (3 fields). Per-agent, per-field reliabilities from dev. LIMINAL request: every
agent's field values as claims; with checks, each agent's own arithmetic as checks (subtotal + tax + service = its
total; cash - change = its total; total = subtotal when it reads no tax/service), optionally each agent's item sum as a
claim on the subtotal. Amount tolerance 0. Agents cost $0.17 per 1,000 receipts.

Five agents, test (290 receipts):
| | fields right | receipts fully right | totals right |
|---|---|---|---|
| best agent (DeepSeek V4.1 Flash) | 0.978 | 0.928 | 0.976 |
| majority / weighted vote | 0.989 | **0.969** | **0.986** |
| vote among agents whose arithmetic adds up | 0.986 | 0.959 | 0.986 |
| LIMINAL, claims only | 0.988 | 0.966 | 0.983 |
| LIMINAL + arithmetic checks | 0.987 | 0.962 | 0.983 |
| decide-many + checks + item sums | 0.990 | 0.969 | 0.983 |
Auto-accept (every field accepted): unanimity 27.2% with 0 wrong; "vote adds up" 77.6% with 3 wrong; LIMINAL trust
(claims only) **80.3% with 1 wrong**; with checks 83.4% with 3 wrong; decide-many with checks 85.2% with 4 wrong.
Fewer agents (mean over all teams): with 2 agents LIMINAL trust accepts 79% at 91.7% precision (checks: 85%, 90.6%)
vs "agree and adds up" 46% at 96.4%; with 1 agent 85% at 83.3%. Picking is a tie with weighted vote at every team size.

Why the checks did not help: only 9 of 290 receipts are wrong after a vote, 4 of them where some agent was right and
the arithmetic would say which. In those, most agents made the *same* misreading (e.g. 4 of 5 read subtotal 2,091
for 20,909), so LIMINAL weighs four "independent" claims against two agreeing checks and keeps the wrong value. The
agents are not independent sources on the same document; the reliabilities treat them as if they were. Also seen: in
that receipt the model's correct tax (p 0.58) was overridden by the "too close to call" weighted-vote fallback.
Trust is overconfident at receipt level with one or two agents (per-field reliabilities of 0.9-0.99 compound).

Product fix found here (`liminal_api/decide.py`, `_candidates`): when claims within a quantity's tolerance merge, the
reported value is now the exact value with the most summed evidence in the cluster (then most reliable, then most
recent claim). Before, one slightly-off reading from the most reliable source (680,339) replaced four exact ones
(680,500). Quality suite and decide tests unchanged.

Reading: on receipts read by LLM agents, a vote already settles almost everything; LIMINAL's use is the trust gate with
several agents (3x unanimity's auto-accept rate at 1 error in 233), and its arithmetic checks are undercut by
correlated agent errors. Next to fix, in order: (1) treat agents reading the same document as correlated (copy
detection / a shared-input discount on reliability), (2) receipt-level trust that accounts for compounding across
fields, (3) re-test the fallback rule when cross-checks favour the model's pick.

## BL. Phase 1-2 of the merged roadmap: dependence-aware weighting, claim groups, check-aware fallback (2026-12-29)

`scripts/dependence_eval.py` (results `results/dependence/`; first pass without the grouped arm in `v1/`),
`tests/test_decide_groups.py`, `results/receipts/fallback_ablation.json`. No new API calls: the MATH-500, GSM8K and
CORD answers collected in BJ/BK. Ten random dev/test resplits per pool (dev size as originally), test means below.

**Phase 1, dependence-aware weighting (BP-TD style, arXiv 2611.04805).** Pairwise dependence c_ab = same wrong answer
rate on dev; weight w = 1/(1 + lam * sum c), lam chosen on dev; LIMINAL fed decorrelated reliabilities, or one claim
per detected bloc (c >= 0.5).
| test accuracy, mean of 10 resplits | MATH-500 | GSM8K | CORD fields |
|---|---|---|---|
| best single agent | **0.951** | 0.967 | 0.976 |
| majority | 0.923 | 0.968 | 0.985 |
| weighted vote | 0.938 | 0.969 | 0.984 |
| decorrelated weighted vote | 0.938 | 0.969 | 0.985 |
| LIMINAL (decide) | 0.928 | 0.968 | 0.984 |
| LIMINAL, decorrelated reliabilities | 0.931 | 0.968 | 0.985 |
| LIMINAL, one claim per detected bloc | 0.928 | 0.967 | 0.982 |
Gate (5-10% gain): **not met**. Decorrelation vs weighted vote: +0.000 / +0.000 / +0.0007 (4 wins, 1 loss). Five agents
from five providers share few wrong answers (max c 0.33 on MATH-500); lam = 0 is chosen on most splits. Blocs detected
from labels are unstable across resplits and mostly strong agents agreeing against a doubtful gold label, so grouping
them costs 0.15-0.2 points: dependence should come from declared provenance, not be inferred from dev errors.
Stress test, MATH-500 with 3 exact copies of one agent (the same model sampled again): copies of the weakest agent drop
majority vote 0.923 -> 0.723 and LIMINAL 0.928 -> 0.915 (weighted vote unaffected, 0.938); counting the copies once
restores LIMINAL to 0.928 (9 of 10 resplits). Copies of the strongest agent: decorrelation costs 0.9 points (0.951 ->
0.942), as BP-TD predicts when the bloc is the strongest. Scaling reliabilities down does not work for decide: its
features count claims by reliability tier, so a down-weighted copy still counts.
Also seen: LIMINAL (decide) is below the weighted vote on MATH-500 in 9 of 10 resplits (0.928 vs 0.938); its capped
5-tier counts lose information with five sources of widely different accuracy (decide-many's features do not).

Shipped from Phase 1: an optional `group` field on claims (`liminal_api/decide.py`). Claims for the same value that
share a group count as one piece of evidence (the most reliable one); all are still cited. Use it for the same model
sampled more than once, or sites copying one report. Test: four copies of a 0.72 blog outvote a 0.85 registry without
`group`, and do not with it.

**Phase 2, fallback rule.** The "too close to call" vote fallback now does not fire when an independent matched
cross-check supports the model's pick (a check from one of the pick's own sources does not count).
`FALLBACK_RESPECTS_CHECKS` switches it. CORD test, LIMINAL + checks, receipts fully right: no fallback 0.9586, old
rule 0.9621, check-aware 0.9586; trust gates unchanged (83.4% accepted, 3 wrong). It changes two scored receipts:
train082 tax, now right (2,091, supported by subtotal 20,909 + 2,091 = 23,000), and test71 change, now 2,200 where gold
says 22,000; the receipt's own figures (cash 200,200, total 198,000) give 2,200, so that label is doubtful. Decide,
quality-suite and API tests unchanged (108 + 13 pass).

Reading: the correlated-errors problem in these pools is not a weighting problem. Different models make the same
misreading of the same document only occasionally, and no data-driven weight separates those cases from agreement on
the truth. What helps is declared provenance (`group`), which LIMINAL now takes. Problem 1 stays open for shared
misreadings across different models; the next lever is evidence that is independent of the reading itself (a
second OCR, the image, a different extraction route), not a re-weighting of the same agents.

## BM. decide-many's trusted error: a tolerance merge, not staleness; decide-many turned on (2026-12-29)

The planned fix (retrain decide-many on stale-versus-new figures, ~1 h CPU) was not run: the diagnosis showed the
error has a different cause. The quality-suite inflation question sets `prefer_recent: false` and the default 2%
tolerance, so the 13.92 readings (December, 3 sources) merged into the 14.06 cluster (November, CBN official + news):
13.92 was never a separate candidate. Both models report 14.06; decide said 0.63 `check`, decide-many 0.83 `trust`.
With `prefer_recent: true` both pick 13.92. Staleness itself is handled by code (`effective`, stale claims capped at
0.29), not learned, so retraining would not have changed it.

Fixes in `liminal_api/decide.py` (no retraining):
- **Unsettled exact value.** Inside a merged cluster, if another exact value carries at least half the evidence of the
  reported one, the decision is `check`, with the reason naming both values and suggesting a smaller tolerance. A rounded
  report of the same figure (39.7M for 39,654,385; `_rounding`) is agreement, not a rival.
- **Values cut by the candidate cap** (more than 3 distinct values): if the dropped values carry at least half the
  pick's evidence, the decision is `check`. Did not fire on any suite; a guard.

Quality suite (26 questions; right / trusted / trusted wrong): decide 25 / 12 / 0 (unchanged), decide-2 25 / 12 / 0
(unchanged), decide-many 25 / 14 / **1** -> 25 / 13 / **0**. CORD receipts unchanged (tolerance 0 there). decide-many is
now on by default and listed (`LIMINAL_ENABLE_DECIDE_MANY=0` turns it off); `liminal/decide` stays the default model.
API, quality, memory, admin and site tests pass (132 + 79).

## BN. liminal/decide is now the many-report model; long chains still need decide-2 (2026-12-29)

`liminal/decide` now serves the many-report model (`decide_many_liminal.pt`, features v2); `liminal/decide-1` stays
pinned to the first model; `liminal/decide-many` remains as an alias. Quality suite on the served names: decide 25 / 13
/ 0 (right / trusted / trusted wrong), decide-1 25 / 12 / 0, decide-2 25 / 12 / 0. Tests pass (133 + 79).

Long chains (`scripts/chain_check_models.py`: an anchored first figure, each later figure two equally weak readings,
diff checks from a 0.9 ledger linking neighbours; 6 random chains per length; far-end figure right):
| links | decide-1 | decide-2 | decide (many-report) |
|---|---|---|---|
| 2-8 | 6/6 | 6/6 | 6/6 |
| 12 | 4/6 | 6/6 | 4/6 |
| 16 | 6/6 | 6/6 | 6/6 |
| 24 | 2/6 | 6/6 | 2/6 |
| 32 | 6/6 | 6/6 | 6/6 |
Mean accuracy over all figures from 12 links: 0.91-0.99 for the many-report model, 1.00 for decide-2; no model
trusted a wrong figure. The many-report model was trained on the same shallow worlds as decide-1, so it reasons over
chains like decide-1. Next: one model with both (v2 features + decide-2's chain training and reach probe). decide-2's
training (AH, 24 epochs) took about 70 minutes of CPU, so the combined run should take 1-1.5 hours.

## BO. One decide model for many reports and long chains; now the default liminal/decide (2026-12-29)

`scripts/train_deep.py --features v2 --reach-weight 1.0 --threads 4` (new `--features v2`: the many-report worlds of
`src/data/many_reports.py` replace the 1-3 report shallow worlds, and chain worlds are built with v2 candidate
features), seed 0, 24 epochs x 4,000 worlds (half shallow, half chains of 2-10 links), T 6-48, about 40 minutes on 4
cores. Selection on validation (shallow answer + chain far-end at T = 8 x links): epoch 4 (0.9425 / 1.000).
`scripts/eval_combined.py`, results `results/deep_train/combined_eval.json`.

| | decide-1 | decide-2 | decide-many | combined |
|---|---|---|---|---|
| quality suite (right / trusted / trusted wrong) | 25 / 12 / 0 | 25 / 12 / 0 | 25 / 13 / 0 | 25 / 13 / 0 |
| long chains, far end right (10 per length; 8 / 12 / 16 / 24 / 32 / 40 links) | | 10 at every length | 10 / 5 / 9 / 5 / 10 / 10 | **10 at every length** |
| many-report synthetic: test / larger worlds / original 1-3 report worlds | | | 0.980 / 0.982 / 0.964 | 0.977 / 0.978 / 0.962 |
| contested items, original split: MATH-500 / CORD fields / GSM8K | 0.855 / 0.880 / 0.920 | | 0.855 / 0.880 / 0.920 | 0.855 / 0.880 / 0.920 |
No model trusted a wrong figure on any chain. The combined model costs 0.3-0.4 points on the many-report synthetic sets
(below exact Bayes, 0.980) and ties on real data; it matches decide-2 on chains to 40 links. Served as the default
`liminal/decide` (`models/api/decide_combined_liminal.pt`, sha256 in the manifest; limits as decide-2); `decide-1`,
`decide-2` and `decide-many` stay as pinned names. Tests pass (147 here, 193 in LIMINAL-OPENAI after the sync).
Note: on contested MATH-500 items every LIMINAL model is below the weighted vote (0.855 vs 0.873), decide-many
included, so BL's explanation (5-tier bucketing in decide-1) is not the whole cause; open.

## BP. Different kinds of reader on the CORD receipts: text, image and OCR (2026-12-29)

`scripts/receipts_vision_collect.py` (readers), `scripts/receipts_multireader.py` (results
`results/receipts/multireader.json`). New readers on the same 388 receipts (98 dev / 290 test): three vision models
reading the receipt IMAGE (Gemma 4 26B, DeepSeek V4.1 Flash, Tencent Hy4 Flash) and an OCR route (Tesseract 4.1 on the
image, then DeepSeek V4.1 Flash on the OCR text). The five BK text agents read CORD's word annotations. Reliabilities per
reader and field from dev; LIMINAL = the served default (combined) model; `group` = input route (text / image / OCR)
in one arm. API spend about $0.15.

Single readers, receipts fully right (test): DeepSeek on the image 0.948 (best of all nine), Hy4 Flash on the image
0.941, DeepSeek on the text 0.928, Gemma 4 on the image 0.803, the OCR route 0.297 (Tesseract reads these phone photos
of receipts poorly; its dev reliability is low, so the combiners discount it).

| team (cost per 1,000 receipts) | weighted vote | LIMINAL | LIMINAL + checks | auto-accept, LIMINAL trust (accepted / wrong) |
|---|---|---|---|---|
| 5 text ($0.18) | 0.969 | 0.966 | 0.959 | 80.0% / 1 |
| 3 vision ($0.21) | 0.983 | 0.983 | 0.979 | 96.6% / 3 |
| 3 vision + OCR ($0.26) | 0.983 | 0.983 | 0.969 | 93.8% / 3 |
| 1 text + 1 vision + OCR ($0.15) | 0.962 | 0.959 | 0.955 | 90.3% / 8 |
| all nine ($0.43) | 0.983 | 0.983 | 0.983 | **83.4% / 0** |
| all nine, LIMINAL with group = input route | | **0.990** | | 73.4% / 0 |
"All readers agree" accepts 7.6-44.8% with 0 wrong.

Reading: readers that see different inputs fix most of the shared-misreading problem (problem 1): image readers lift
the best team from 0.969 to 0.983, and mixing text, image and OCR gives the safest gate measured (83% of receipts
auto-accepted with no error among 242) and, with `group` = input route, the most receipts fully right (0.990, 287 of 290;
weighted vote 285). The LIMINAL-over-vote margin is 2 receipts, within noise. Small mixed teams make trust
overconfident (8 errors at 90% accepted), as in BK.

## BQ. Record-level trust and the cheapest safe team (CORD receipts, 2026-12-30)

`scripts/receipts_record_trust.py` (results `results/receipts/record_trust.json`, `record_rules.json`). No API calls.
Teams: every 2- and 3-reader team from DeepSeek and Mistral on the text and DeepSeek, Hy4 and Gemma 4 on the image.
Record-level accept rules, thresholds fitted on dev (98 receipts, target 99% precision), scored once on test (290):
- **min rule** (lowest field confidence >= threshold): no threshold reaches 99% on dev for any team, so it accepts
  nothing. Wrong receipts usually have every field at high confidence; confidence alone cannot find them.
- **record model** (logistic regression on lowest / mean confidence, number of fields, picks add up, lowest reader
  agreement): cuts errors on small teams but at a large coverage cost (e.g. DeepSeek text + Hy4 image: field rule 96.6%
  accepted with 6 wrong -> 40.0% with 1 wrong); on all nine it is no better than the field rule (76.9% / 1 vs 83.4% / 0).
  98 dev receipts are too few to fit it at 99%.
- **field rule + the picked figures add up**: roughly halves the errors for about 10 points of coverage on small teams.
Best cheap team: DeepSeek on the text + DeepSeek and Hy4 on the image ($0.195 per 1,000 receipts): 0.983 fully right
(as all nine at $0.43); field rule accepts 99.3% with 3 wrong. Checked against the images: train0153's gold total
(570,000) is an annotation error (the receipt prints Rp57,000, as picked); train0147 prints two subtotals and a
total before and after rounding, so either reading is defensible; train081 is a real error (the receipt prints cash
35,000 against a total of 36,000 with change 0, and the image readers "corrected" it to 36,000). So about 1-2 real
errors among 288 accepted. Reading: record-level trust is limited by data (labelled receipts) more than by method;
with ~100 labelled records the best lever is a diverse team, plus "picks add up" where a lower error rate is worth
the coverage.

## BR. Require independent agreement for `trust` (2026-12-30)

`liminal_api/decide.py`: request field `min_independent` (1-10). A pick is `trust` only if at least that many
independent sources back it: claims count once per `group`, else per `source`, else per claim; stale claims do not
count. Otherwise the label is `check` with the reason "only N independent sources back this value"; the pick does not
change. `INDEPENDENT_CHECKS_COUNT` (whether a supporting check from outside the pick's sources counts as one more) is
**off**, chosen on dev (below). Measured by `scripts/independent_trust_eval.py` (results
`results/independent_trust/result.json`), served default model, temperature 1, cached answers only (no API calls).

Quality suite (26): min 1 -> 25 right / 13 trusted / 0 wrong; min 2 and 3 -> 12 trusted / 0 wrong (the companies
income tax rate, right but from one source). GSM8K and MATH-500 (five agents): **no change at any minimum**
(GSM8K test 97.7% trusted / 13 wrong; MATH-500 test 80.8% / 2): every trusted answer already had at least three agents
agreeing, so the remaining trusted errors are answers several agents got wrong together.

CORD receipts, every 1-, 2- and 3-reader team from the BQ pool (25 teams) plus all nine; field rule (a receipt is
accepted when every field is `trust`); mean accepted share / total wrong over the teams of each size:
| group, claims only | team size | dev min 1 | dev min 2 | test min 1 | test min 2 | test min 3 |
|---|---|---|---|---|---|---|
| each reader | 1 (5 teams) | 94.3% / 61 | 0% / 0 | 93.1% / 141 | 0% / 0 | 0% / 0 |
| each reader | 2 (10) | 90.2% / 47 | 59.2% / 28 | 92.1% / 69 | 62.5% / 28 | 0% / 0 |
| each reader | 3 (10) | 92.2% / 32 | 61.2% / 28 | 95.7% / 48 | 67.1% / 23 | 49.0% / 7 |
| each reader | 9 | 81.6% / 1 | 70.4% / 1 | 83.5% / 0 | 73.8% / 0 | 63.8% / 0 |
| input route | 2 (10) | 89.7% / 46 | 36.0% / 15 | 91.4% / 69 | 38.0% / 18 | 0% / 0 |
| input route | 3 (10) | 89.6% / 25 | 51.0% / 19 | 93.1% / 39 | 55.6% / 14 | 0% / 0 |
With the readers' own arithmetic also sent as checks, counting an independent check as a source added trusted errors
on dev (input route: 2 readers 20 vs 15, 3 readers 22 vs 19), so it is off (test agrees: 26 vs 18, 38 vs 15).

Reading: the rule does what it says, but for teams it is a blunt instrument. It removes every confident error of a
single reader (which can never be cross-checked) and about 40% of a 2-3 reader team's errors, at about 30 points of
auto-acceptance: the fields it stops trusting are mostly ones only one reader reported, which were usually right,
and the errors that remain are misreadings the readers share. Per field it is the right default only when nothing
is known about the caller (BT); as a record-level gate it belongs in the record verdict (BS). Tests:
`tests/test_independent_trust.py`.

## BS. A record-level verdict in the API (2026-12-30)

Every decide response now has `record`: `{"trust", "reasons", "fields", "trusted_fields", "checks": {"relations",
"hold", "fail", "unverifiable"}}`. `trust` only if (1) every field is `trust`; (2) the picked figures add up: for each
relation sent as checks (same kind, quantities and scale) at least one sent check holds with the picked values
(readers that misread a figure send checks with their own reading, so not every check can hold); a relation with a
quantity that has no pick is unverifiable and blocks the record; (3) at least 2 independent sources back every pick
(`RECORD_MIN_INDEPENDENT`). Each failing condition adds a plain reason. No fitted thresholds. SKILL.md documents it.

`scripts/receipts_record_verdict.py` (results `results/receipts/record_verdict.json`), the BQ teams plus single
readers, readers' arithmetic sent as checks, served model, per-field min_independent 1. Test (290), accepted / wrong:
| team | group | field rule | field + adds up (BQ) | **record verdict** |
|---|---|---|---|---|
| any single reader | - | 85-100% / 12-50 | 77-89% / 4-27 | **0% / 0** |
| DeepSeek text + Hy4 image | either | 97.9% / 8 | 88.6% / 5 | **74.5% / 3** |
| DeepSeek text + DeepSeek image | either | 99.0% / 7 | 87.6% / 5 | **77.6% / 4** |
| DeepSeek text + DeepSeek image + Hy4 image (BQ's cheapest safe team) | route | 98.3% / 5 | 88.3% / 4 | **57.9% / 1** |
| DeepSeek text + Hy4 + Gemma image | route | 97.9% / 7 | 89.7% / 5 | **55.9% / 0** |
| all nine | route | 77.9% / 4 | 71.0% / 4 | **54.1% / 1** |
| any team of image readers only | route | 86-98% / 4-6 | 82-90% / 4 | **0% / 0** (one route = one source) |

Reading: the record verdict brings every mixed team to 0-4 wrong receipts, close to the floor BQ found by looking at
the images (two of the remaining "errors" there were an annotation error and an ambiguous receipt), at the cost of
coverage: 46-78% accepted instead of 85-99%. The same-model pair (DeepSeek on text and on image) keeps 4 errors: the
two routes share a model and its misreadings. The verdict is a safe gate for the pilots; the coverage it gives up is
what a trained record model (needs a few hundred labelled records) could win back. Tests: `tests/test_record_verdict.py`.

## BT. A safe default for callers who send no temperature (2026-12-30)

`scripts/safe_default_eval.py` (results `results/safe_default/result.json`): grid over a built-in temperature
(1, 1.5, 2, 3) and the default min_independent (1, 2) for requests with no temperature and no `group`, on the quality
suite, GSM8K, MATH-500 and receipts (single readers, four pairs, one triple and all nine, readers' checks sent).
Receipts here count the two DeepSeek readers as one source (same `source` name, no group), as an uncalibrated caller
would send them. This grid ran before BR switched check counting off, so its min-2 receipt rows count checks.
| setting | quality trusted / wrong | GSM8K dev / test | MATH-500 dev / test | receipts dev / test |
|---|---|---|---|---|
| T 1, min 1 (before) | 13 / 0 | 96.5% / 14, 97.7% / 13 | 83.3% / 0, 80.8% / 2 | 94.2% / 88, 93.6% / 188 |
| **T 1, min 2 (chosen)** | 12 / 0 | 96.5% / 14, 97.7% / 13 | 83.3% / 0, 80.8% / 2 | 30.4% / 11, 31.0% / 17 |
| T 1.5, min 2 | 10 / 0 | 93.0% / 8, 94.1% / 12 | 78.3% / 0, 72.7% / 1 | 30.4% / 11, 30.8% / 16 |
| T 3, min 2 | 7 / 0 | 78.0% / 5, 77.5% / 9 | 70.0% / 0, 64.6% / 1 | 30.1% / 10, 30.5% / 12 |

**Choice, and a deviation from the pre-set rule.** The script ranks by dev trusted errors, then coverage; that puts
T 3 / min 2 first (15 dev errors vs 25). It was not adopted: the rule had no coverage limit, and T 3 buys 9 fewer GSM8K
dev errors with 18.5 points of GSM8K coverage (the answers it stops trusting are 88% right), moves test only 13 -> 9,
and turns two-source official figures (the demo's MSME count, the API test's SME count) into `check`. The independence
rule alone brings receipts from 88 to 11 dev errors at no cost on maths. So the shipped default is
`UNCALIBRATED_TEMPERATURE = 1.0`, `UNCALIBRATED_MIN_INDEPENDENT = 2`: a request is uncalibrated when it sends no
`temperature` and the engine has none set. A fitted temperature (or `Engine.temperature`) restores the as-trained
policy (min 1); an explicit `min_independent` always wins. Responses carry `calibration` saying which policy applied.
Agent memory's internal engine and the pinned `liminal/decide-1` and `decide-2` are set as calibrated, so their
behaviour is unchanged. Effect on the published quality suite: liminal/decide 13 -> 12 trusted, 0 wrong (test updated).
Not removed: GSM8K's 13 and MATH-500's 2 trusted test errors, which are shared wrong answers; no default fixes those.

## BU. CONFLICTS pilot: 20 questions through liminal/documents (2026-12-30)

Data: Google's `rag_conflicts` (arXiv 2506.08500, Apache 2.0), `DATA/CONFLICTS/conflicts.jsonl`: 458 questions, ~9
search results each (title, URL, date, full page text, a 512-token window; 675 results have an empty window),
`conflict_type` (No conflict 161, Complementary 115, Conflicting opinions 115, Outdated 62, Misinformation 5) and
`correct_answer`, which is **empty for 221 questions** (almost all opinions and complementary ones). Answers are free
text, so the benchmark is for liminal/documents, not decide.

`scripts/conflicts_pilot.py` (results `results/conflicts_pilot/result.json`, every call cached): 20 questions
stratified with seed 0 (6 no conflict, 6 outdated, 2 misinformation, 3 opinions, 3 complementary); each search result
is one document (title, date, window or snippet); liminal/documents with `verify=true`; an LLM judge (DeepSeek V4.1
Flash) compares answers with the gold answer where there is one. Spend **$0.054**.
- Returned answers: 13 of 14 gradable right; LLM alone also 13 of 14 (the miss: an Olympiad host whose gold answer is
  "Bolovia", both said Alexandria). 0 trusted errors; 6 of 20 trusted.
- Labels: opinions and complementary questions all `check` (right); but 4 of 6 no-conflict questions are `check`.
  The cause is answer matching in `verify`: equivalent forms ("5" / "five", "15th August 1972" / "August 15, 1972",
  "New York" / "New York City" passes, others not) count as disagreement.
- LIMINAL's own answers (before the API falls back to the LLM on disagreement) are weaker than the returned ones: the
  RAMDocs-trained model often returns several answers (all valid answers is RAMDocs' task), keeps outdated ones
  ("The Boy and the Heron" plus "Soul (2020)"; it does not see dates), and missed one outright (Colombia and Brazil for
  "most visited country in South America", gold Argentina).

Before the full run (from 15 Jan 2027): (1) normalise answers before matching (numbers, dates, aliases), or let the
judge decide agreement; (2) give the documents model the dates, or prefer recent documents for "latest/current"
questions; (3) grade in two parts: answer correctness against the gold answer for the 237 questions that have one,
and the expected behaviour for the rest (opinions and complementary: say the sources differ, `check`); (4) the full
run at this rate costs about $1.25 for 458 questions.
