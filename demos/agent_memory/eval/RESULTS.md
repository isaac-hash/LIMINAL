# Agent memory: synthetic study, first results (2026-12-25)

Run: `python demos/agent_memory/eval/synthetic.py` (3.7 s on CPU, no LLM calls). Raw numbers: `results_synthetic.json`.

## Setup

- **Users:** 400 dev users (reliabilities measured here) and 600 test users (scored once). Each has 30 chat sessions
  and six facts that change over time: city, employer, diet, car, number of dogs, number of cats.
- **Mentions** (`memory/world.py`): firm updates, passing mentions, plans, other people's views, assistant guesses,
  hypotheticals, slips (corrected or not) and announced changes that fell through. About 20% of real changes are
  never announced firmly. A slip or a fake announcement looks like an ordinary update to the memory system.
- **Questions:** "what is X now?" for every fact with at least one mention: 3,559 questions, 2,916 with conflicting
  mentions.
- **Extraction is perfect** (oracle): every arm sees the same mentions, tagged with how they were phrased and when.
- **Reliability table:** P(mention is the current value | phrasing, whether a later firm statement contradicts it,
  age), measured on the dev users. The generator knows nothing about LIMINAL's tiers.

## Accuracy

| subset | n | latest wins | latest firm wins | best single (calibrated) | weighted vote | **LIMINAL** |
|---|---|---|---|---|---|---|
| all | 3,559 | 0.701 | 0.786 | 0.826 | 0.826 | **0.828** |
| conflicting mentions | 2,916 | 0.669 | 0.773 | 0.822 | 0.822 | **0.824** |
| answerable (true value was mentioned) | 3,361 | 0.742 | 0.832 | 0.875 | 0.875 | **0.876** |
| conflict, categorical | 2,258 | 0.642 | 0.803 | 0.843 | 0.848 | **0.849** |
| conflict, dogs/cats (with total cross-check) | 658 | **0.764** | 0.669 | 0.751 | 0.734 | 0.739 |

McNemar on all questions: LIMINAL beats latest-wins (616 wins / 166 losses, p < 1e-60) and latest-firm (257 / 108,
p < 1e-14). It **ties** the calibrated rules: best single 176 / 171 (p = 0.83), weighted vote 68 / 63 (p = 0.73).

## Auto lane (answer without asking the user)

| subset | LIMINAL `trust`: coverage / error rate | latest-firm "sure" rule: coverage / error rate |
|---|---|---|
| all | 67% / 11.2% | 76% / 13.5% |
| answerable | 67% / 5.8% | 76% / 8.5% |

## Findings

1. **Keeping every mention and weighing it beats overwriting.** +12.6 points over latest-wins and +4.2 over a
   well-tuned "firm statements only" store.
2. **The gain comes from the measured reliability table, not from LIMINAL itself.** A single best claim or a
   weighted vote with the same reliabilities ties LIMINAL. This matches the GINE result: the value is in the design
   around the model (keep all mentions, measure reliability, decide per fact).
3. **The `trust` label does not transfer to memory.** In AP and on the synthetic worlds, `trust` answers were right
   99–100% of the time; here 5.8% of `trust` answers on answerable questions are wrong, and confidence 0.9–1.0 is only
   about 89% accurate. Two causes:
   - **Wrong mentions are correlated.** An out-of-date value gets repeated by passing mentions, family and old
     updates, while LIMINAL's training worlds spread wrong reports over independent decoys.
   - **Silent changes.** About half of `trust` errors are facts whose current value was never mentioned. No memory
     system can get these; the honest behaviour is to ask now and then about facts that are old.
4. **The pet-total cross-check doesn't help:** total mentions go stale just like the parts. Latest-wins is best on
   counts, because count mentions are mostly firm and recent.

## What this means for the pitch

- Don't sell "LIMINAL makes agent memory more accurate" on these numbers: a calibrated vote does the same.
- What a memory product would actually use: keep all mentions, measure phrasing reliability, and ask the user when
  sources disagree. The `trust`/`check` lane is the feature, **but it needs retraining on correlated-staleness worlds**
  before it can be relied on here.

## Next

1. Train a decide model on worlds where wrong reports are correlated (a stale value repeated), then rerun. Target:
   `trust` error under 2% on answerable questions.
2. Real data: LongMemEval's 78 knowledge-update questions (oracle sessions first, so retrieval doesn't confound it),
   with DeepSeek extracting mentions per question. Needs your OpenRouter key in your own terminal.
3. Add the classic LLM-driven update (Mem0-style ADD/UPDATE/DELETE with DeepSeek) as a baseline on the same data.
