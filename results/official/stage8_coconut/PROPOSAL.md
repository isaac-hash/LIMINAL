# Stage 8 proposal: LIMINAL against Coconut on official ProsQA

Status: draft for the user's decision. Nothing here has been run.

## 1. Why this comparison, and what makes it fair

Coconut (Hao et al., 2024, "Training Large Language Models to Reason in a Continuous Latent Space") is the reasoning engine that ProsQA was built for. It fine-tunes GPT-2 (124M parameters) to feed its last hidden state back as the next input ("continuous thoughts") after a multi-stage curriculum that replaces written chain-of-thought steps. Its published ProsQA result is about 97% test accuracy (one secondary summary quotes 96.6%; the paper's own table has to be checked in 8.0), against about 77% for chain-of-thought and about 77% for no-CoT. A 2026 paper retrained GPT-2 with the original Coconut codebase, so the code runs outside the authors' setup.

A comparison is only meaningful when these hold; each is a requirement of this stage:

| Requirement | Why |
|---|---|
| **Text in.** LIMINAL reads the ProsQA question text, not parsed facts | Coconut reads text. On parsed facts BFS also scores 1.000, so a result there says nothing about reasoning. |
| **Official split, test scored once** | The standing protocol. Selection on valid only. |
| **No shortcut credit** | Report the in-degree-tied subset, the no-edges / rewired / options-swapped ablations. |
| **Costs reported** | Parameters (about 70k vs 124M), training examples, training compute, latent steps per question. |
| **Same harder cells for both** | 97% on ProsQA's 3–6 hop graphs does not show depth extrapolation. Our Stage 4–7 harder cells (to 48 hops, 128 nodes) exist; Coconut can be run on them if we can train it. |

## 2. The input problem (the hard part)

Stage 6 is the only text track and its results limit what is possible:

- **6A (entities identified by name, edges learned from the sentences):** gate passed on the official-style data (valid 1.000, edge F1 0.989); on harder tied-in-degree graphs LIMINAL kept an exact graph to 48 hops at T = H.
- **6B (entities, edges and query roles all learned):** passed the gate in distribution (0.997) but both LIMINAL and soft GIN-max were at chance past 6 hops, and answer-only training found only the in-degree shortcut.

Official ProsQA sentences are templated ("Every X is a Y."; "Is Tom a A or B?") and concept names are made-up words reused across examples. A 6A-style front end (a learned model maps each sentence to edge logits, entity identity is given by string match, as a tokenizer would) is the defensible minimum. State this plainly in the report: it is a stronger input contract than Coconut's, because Coconut has to resolve names inside GPT-2's embeddings.

## 3. Options for the Coconut side

| Path | What it gives | Cost | Verdict |
|---|---|---|---|
| **A. Published numbers only** | LIMINAL text track vs the paper's 97% | Low | Easy but not a controlled comparison; same split, different training budgets and input handling |
| **B. Run the official Coconut code ourselves** (GPT-2, curriculum stages) | Coconut on the same files, same test, and on our harder cells | Needs a GPU. CPU training of a 124M model for the multi-stage schedule is not realistic on this machine. | The comparison the project needs; requires compute access |
| **C. Small Coconut at our scale** (small GPT-2 trained from scratch with the Coconut recipe, CPU) | Same-compute comparator for the method | Medium; a weaker model than the published one | Useful as an addition, not as "the Coconut result" |

Recommended: **A as the first, cheap deliverable and B for the final claim**, with C only if B is not possible.

## 4. Phases

| Phase | Content | Gate |
|---|---|---|
| **8.0** Protocol audit | Read the official ProsQA files and the Coconut paper's table (exact test number, latent steps, training budget); write the text adapter for the question format; check that no field leaks the answer | Adapter reproduces the stored graph edges on 100% of valid examples |
| **8A** LIMINAL from text on official ProsQA | The 6A-style front end plus the Stage 4e processor, trained on official train, selected on valid; ablations; in-degree-tied subset; test once | Valid ≥ 0.97 **and** no-edges / rewired ≈ 0.5 **and** tied subset ≥ 0.9 |
| **8B** Coconut on the same data | Path B or C, same data, seeds, test once | The reported Coconut number reproduced within about 2 points, or the gap reported |
| **8C** Harder cells for both | Our harder synthetic graphs (depth, size) rendered as text; both models trained on official train only, then evaluated | Report, whatever it shows |

## 5. What would make the claim

- **Strong:** LIMINAL from text ≥ Coconut on official test **and** exact on harder cells where Coconut falls off, with costs stated.
- **Honest but weaker (and already likely):** LIMINAL matches Coconut on official ProsQA at about 1/1,700 of the parameters with a given entity-identity contract, and extrapolates in depth where we can show Coconut does not.
- **A failure** (8A gate not met: the text front end breaks depth as in 6B) is a valid, reportable result and returns the project to the front-end problem.

## 6. Decisions needed from the user

1. **GPU access** for path B (a rented GPU, a time budget in hours, a cost ceiling), or accept path A + C.
2. **Input contract:** is string-match entity identity (6A) acceptable as the minimum front end, or must entities be learned from raw tokens (6B-style, known to be fragile)?
3. **Which Coconut variants to compare:** the published curriculum model only, or also its ablations (pause tokens, no curriculum).
