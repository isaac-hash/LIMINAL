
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
