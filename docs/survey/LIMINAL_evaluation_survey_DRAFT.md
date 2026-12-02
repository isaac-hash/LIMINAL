# LIMINAL expert evaluation survey (DRAFT for supervisor approval)

Status: draft, not approved, not sent. Must match the approved UREC2 and the Participant Information Sheet (PIS).
Platform settings (Google Forms): do **not** collect email addresses; do not require sign-in; one response per person is
not enforced (it would require sign-in); "Edit after submit" off; results summary hidden from respondents.
Estimated time: 15–20 minutes. Target: 6–10 computing/AI researchers and practitioners (purposive sample).

Figures 1–9 are in `docs/survey/figures/` (made by `scripts/make_survey_figures.py` from committed result files;
Figure 6 runs the frozen 4e model on one validation question). Each figure has a number, a title and its source. Wording of results must not overstate them (see the notes under each section).

---

## Section 1. Information and consent

Text: short version of the PIS, plus a link to the full PIS.
- Title of the study, purpose (one paragraph, plain language), what you will do, about 15–20 minutes, online only.
- Responses are anonymous: no names, emails or IP addresses are collected. Do not include personal or identifying
  details in free-text answers.
- You may stop at any time before submitting. Because responses are anonymous, a submitted response cannot be
  identified and withdrawn afterwards.
- Legal basis, data controller, storage and deletion, contacts (researcher, supervisor, DPO, Head of Research Ethics),
  and the ethics approval reference **[ETHICS REFERENCE: get the real number from the supervisor / Blackboard record; do not invent one]**.

Required checkboxes (all must be ticked to continue; if any is not ticked, the form ends):
1. I have read the participant information and had the chance to ask questions.
2. I understand that taking part is voluntary and that I can stop at any time before submitting.
3. I understand that my anonymous responses will be used in a dissertation and possibly in academic publications.
4. I am 18 or over and agree to take part.

---

## Section 2. About you (non-identifying, to describe the sample)

Q1. Which best describes your current role? (single choice)
Postgraduate student (computing/AI) · PhD student or researcher · Academic staff · Industry ML/AI practitioner ·
Software engineer · Other (please specify)

Q2. Years of experience with machine learning or AI. (single choice)
Under 1 · 1–2 · 3–5 · 6–10 · More than 10

Q3. How familiar are you with each of the following? (grid: Not familiar · Slightly · Moderately · Very)
- Chain-of-thought reasoning in large language models
- Graph neural networks (GNNs)
- Latent / continuous reasoning (e.g. Coconut)
- External memory architectures (e.g. memory networks, Neural Turing Machines)

---

## Section 3. What LIMINAL is (read, then answer)

**Figure 1. LIMINAL architecture** (`fig1_architecture.png`). Facts enter entity slots; edges come from the facts; the same message-passing
step runs T times; a readout picks one of two answers. Stage 7 adds a key-addressed external store with learned write
and halt decisions, so the model can reason over a graph split into pages.
(Source: architecture diagram for the report, Stage 4e config and Stage 7 model.)

Plain-language summary for participants (about 120 words): what ProsQA asks ("Is Tom a A or a B?" over a graph of
made-up concepts), that the model reasons in internal vectors rather than in written steps, that it is small (about
70,000 parameters, against 124 million for the GPT-2 model used by Coconut), and that **it is given the facts already
parsed, while Coconut reads text**.

**Optional (for participants who want more detail): Figure 9. How LIMINAL reasons, step by step**
(`fig9_explainer.png`). A five-sentence example question; four panels show the "reached" signal moving one hop per
step until one option is reached. In Google Forms, put it in its own optional section ("Show me a worked example"),
so the 15–20 minute estimate still holds for those who skip it.

Q4. After reading the description, how well do you understand how LIMINAL reaches an answer? (1 = not at all,
5 = completely)

---

## Section 4. Results

**Figure 2. Accuracy on official ProsQA** (`fig2_official_test.png`). LIMINAL 4e: 500/500 on each of 3 seeds.
Reference points: a plain breadth-first search over the same facts also scores 100%; Coconut's published result is
97.0% ± 0.3 from text (Hao et al., 2024, Table 1) (reported in the paper, not run in this study).
(Source: results/official/stage3_full_runs, stage4_harder 4e; Coconut paper.)

**Figure 3. Longer proofs than seen in training, with exactly enough steps** (`fig3_depth.png`). LIMINAL 4e vs
GIN-max with and without the probe, 8–48 hops, steps = hops; each seed shown. With twice the steps all reach 100%.

**Figure 4. Accuracy against compute (reasoning steps)** (`fig4_accuracy_vs_steps.png`). LIMINAL 4e: chance until
the number of steps reaches the proof length, exact from then on, still exact at 128 steps. (This replaces the
"Pareto efficiency curves" named in the ethics form: accuracy against compute.)

**Figure 5. Reasoning over a graph split into pages (Stage 7, test)** (`fig5_stage7_store.png`). LIMINAL + store,
GIN-max + store, last-page carry, no store; ties except depth 12, where the lead is mostly from learned halting (7E).

**Figure 8. Accuracy profile across the tests** (`fig8_radar.png`). Radar of six measured accuracies (official test,
128-node graphs, 24 and 48 hops, 16 pages, paged depth 12) for LIMINAL, GIN-max with the same probe, and the transformer
baselines; radius starts at 40%. Show it after Figures 2–5 as a summary, not instead of them.

Q5–Q10: rate your agreement (Strongly disagree · Disagree · Neutral · Agree · Strongly agree)
5. The results are presented clearly enough for me to judge them.
6. The comparison with the baselines (GIN-max, breadth-first search, no-store) is fair.
7. Reaching 100% on ProsQA with parsed facts says little about reasoning from natural language. *(reverse-keyed)*
8. The external store adds something a model without memory could not do on the paged task.
9. A model of this size (about 70,000 parameters) is a credible alternative for structured multi-step reasoning.
10. The limitations of these results are stated clearly.

Q11. (optional, free text) What, if anything, would make these results more convincing to you?

---

## Section 5. Inspecting the reasoning

**Figure 6. What the model holds at each step** (`fig6_reach_heatmap.png`). For one ProsQA question: for each slot (entity) and each reasoning step, the
model's probe value for "reached from the root". Shows the reached set growing one hop per step.
(Source: frozen 4e model, reach probe. Note: the probe is trained with labels from the input graph.)

**Figure 7. Does the model really use its store?** (`fig7_store_tests.png`). Accuracy when the store is intact, emptied, taken from another
episode, given another episode's contents, shuffled, or has the key of the record the answer needs swapped.
(Source: stage7_workspace 7A/7B workspace tests.)

Q12–Q15: rate your agreement (same 5-point scale)
12. Figure 6 lets me follow how the model reaches its answer.
13. The store tests in Figure 7 are easier to check than a written chain of thought.
14. Written chain-of-thought text is easier for me to check than these internal visualisations. *(reverse-keyed)*
15. The store tests in Figure 7 convince me the model actually uses its memory.

Q16. (optional, free text) What would you need to see to trust or debug a model that reasons in latent space?

---

## Section 6. Usefulness and adoption

Q17–Q20: rate your agreement (same scale)
17. An approach like this could be useful in my field or work.
18. Requiring the input as parsed facts (rather than text) is a serious barrier to using it. *(reverse-keyed)*
19. The small model size and low compute needs are a practical advantage.
20. I would consider this kind of latent workspace for tasks over knowledge graphs or structured data.

Q21. (optional, free text) What are the main barriers or risks to using this approach in practice?
Q22. (optional, free text) Any other comments on the work?

---

## End page (debrief)

Thank you. Summary of what the study is testing and what is already known (one paragraph: given-graph accuracy is
exact; an aligned GNN ties it; learning the graph from text did not hold past 6 hops). Contacts again. How to see the
results: [CHECK: fill PIS section 19, e.g. "a summary will be available from the researcher after [date]"].

---

## Notes for the researcher (not shown to participants)
- Analysis plan (as approved): descriptive statistics for Q4–Q20 (median, distribution; reverse-key Q7, Q14, Q18
  before summarising); thematic analysis (Braun & Clarke) of Q11, Q16, Q21, Q22. With 6–10 participants, do not run
  significance tests.
- Figures are produced; re-run `python scripts/make_survey_figures.py` if any result changes. Coconut's ProsQA figure
  is checked: 97.0% ± 0.3 (paper Table 1, v4).
- The ethics form's "Pareto efficiency curves" = Figure 4 (accuracy vs compute); "latent workspace heatmaps" =
  Figure 6. Tell the supervisor the wording changed.
- Supervisor must approve the embedded consent before any data collection (UREC2 note 4).
- AI use: this draft was prepared with AI assistance; record that in the AI declaration and review/own the wording.
