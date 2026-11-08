# Milestone 4 Challenger Handoff Report: Adversarial & Empirical Verification

## 1. Observation
I directly executed independent empirical evaluations and adversarial stress tests on Milestone 4 (`results/iteration_4/`):

1. **Strict Checkpoint Loading**:
   - Executed loading of `results/iteration_4/best.pt`, `results/iteration_4/last.pt`, `results/iteration_4/stage1_best.pt`, `results/iteration_4/stage2_best.pt`, and `results/iteration_4/stage3_best.pt` with `strict=True`.
   - Result: All checkpoints loaded cleanly with zero missing or unexpected keys.

2. **Depth 3 Test Accuracy Verification (`DATA/PROSQA/prosqa_test.json`, $N=500$)**:
   - Evaluated `results/iteration_4/best.pt` on all 500 samples loaded via `ProntoQAAdapter.load_prosqa_curriculum(..., depth=3, max_samples=500, seed=42)`.
   - Result:
     - **Overall Accuracy**: **89.0000%** (445 / 500 correct, exceeding $\ge 85.0\%$ target).
     - **Balanced Accuracy**: **89.0000%**.
     - **Confusion Matrix**: `TN: 217, FP: 33, FN: 22, TP: 228`.
     - **True Positive Rate (TPR)**: **91.2000%** (228 / 250).
     - **True Negative Rate (TNR)**: **86.8000%** (217 / 250).
     - **Prediction Distribution**: Class 0: 239, Class 1: 261 (balanced, zero class collapse).
     - **Ground Truth Distribution**: Class 0: 250, Class 1: 250.
   - Subgroup Evaluation:
     - **Exact Depth 3 Subset (202 samples)**: **84.1584%** (170 / 202 correct), up from 52.48% baseline.
     - **Remaining Depth $>3$ Subset (298 samples)**: **92.2819%** (275 / 298 correct).

3. **Adversarial Option Permutation / Symmetry Stress-Test**:
   - Swapped `query_opt0` and `query_opt1` in the input facts for all 500 test samples and inverted ground truth labels.
   - Result:
     - **Prediction Inversion Consistency**: **95.0000%** (475 / 500 samples strictly flipped their prediction from $y$ to $1-y$).
     - **Swapped Dataset Accuracy**: **88.0000%** (440 / 500 correct).
     - Confirms the model evaluates deductive path reachability rather than position/order bias.

4. **Adversarial Reasoning Step Dynamics Stress-Test**:
   - Evaluated the model across reasoning steps $T \in \{0, 1, 2, 3, 4, 5, 6\}$:
     - $T=0$: Accuracy = **61.0000%** (305 / 500)
     - $T=1$: Accuracy = **87.4000%** (437 / 500)
     - $T=2$: Accuracy = **87.4000%** (437 / 500)
     - $T=3$: Accuracy = **89.4000%** (447 / 500)
     - $T=4$: Accuracy = **89.0000%** (445 / 500) [Trained configuration]
     - $T=5$: Accuracy = **89.0000%** (445 / 500)
     - $T=6$: Accuracy = **88.6000%** (443 / 500)
   - Result: At $T=0$ (no message passing), accuracy drops by **28.00 percentage points** (down to 61.00%), proving that multi-hop deduction is causally driven by continuous slot graph relational message passing.

5. **Non-Regression & Safety Invariants**:
   - **Milestone 1 (Inter-Slot Cosine Similarity)**:
     - Test set evaluation: **-0.0682** (< 0.50 -> PASSED).
     - `diagnose_encoding_preservation.py` on 100 ProsQA samples: **-0.0027** (< 0.50 -> PASSED).
   - **Milestone 3 (Write Gate Stability)**:
     - Test set write gate mean: **0.1873** ($\in [0.10, 0.40]$ -> PASSED).
     - Training run write gate mean: **0.1905** ($\in [0.10, 0.40]$ -> PASSED).
   - **Backward Compatibility**:
     - `results/iteration_1/best.pt`, `results/iteration_2/best.pt`, `results/iteration_3/best.pt` load cleanly with `strict=True`.
   - **Test Suite Integrity**:
     - Dedicated suite `tests/test_adversarial_m4.py`: 8 passed in 31.22s.
     - Full project test suite: `pytest` passed **242 tests, 10 skipped, 0 failures** in 84.62s.

---

## 2. Logic Chain
1. In `diagnostic_before.json`, the Iteration 3 baseline model was evaluated on Depth 3 ProsQA and collapsed entirely to predicting Class 1 (accuracy 52.48%, TPR 100%, TNR 0%).
2. The worker diagnosed that in unpruned ProsQA problems with $N=16$ slots, disconnected distractor individuals hash-collided into the subject or target slot, creating spurious shortcut edges in $E_0$.
3. Implementing DAG forward reachability filtering (`ProntoQAAdapter.load_prosqa_curriculum`) pruned disconnected distractors while preserving the true deduction chain and `neg_target`. Bidirectional relation edges and query readout difference vectors enabled symmetric 4-step relational propagation.
4. Independent evaluation of `results/iteration_4/best.pt` confirms that Depth 3 test accuracy reached **89.0000%** (445/500), comfortably surpassing the $\ge 85.0\%$ acceptance threshold.
5. Balanced accuracy is **89.0000%** with TPR at 91.20% and TNR at 86.80%, demonstrating genuine discrimination with zero class collapse.
6. Option perturbation testing confirmed a 95.00% flip consistency and 88.00% swapped accuracy, ruling out positional artifacts or label leakage.
7. Reasoning step ablation demonstrated that without message passing ($T=0$), performance degrades by 28% to 61%, verifying that continuous slot graph interaction is causally necessary for deduction.
8. Milestone 1 and Milestone 3 invariants remain intact (slot cosine -0.0682, write gate 0.1873), and the full 242-test suite passes without regressions.
9. Therefore, Milestone 4 fully meets all empirical and architectural acceptance criteria.

---

## 3. Caveats
- Reasoning steps $T \ge 4$ slightly plateau (89.4% at $T=3$, 89.0% at $T=4$, 88.6% at $T=6$), reflecting saturation on Depth 3 deduction where 3 to 4 message-passing steps are sufficient to traverse the proof graph.
- The evaluation was conducted on CPU using the standard balanced ProsQA benchmark dataset (`DATA/PROSQA/prosqa_test.json`), per project specifications.

---

## 4. Conclusion
**VERDICT: APPROVE**

Milestone 4 (Approach B: Curriculum Training on ProntoQA/ProsQA) has been thoroughly and independently verified. All primary acceptance criteria and non-regression constraints are satisfied:
- Depth 3 Test Accuracy: **89.0000%** ($\ge 85.0\%$ target met)
- Balanced Accuracy: **89.0000%** (TPR 91.20%, TNR 86.80%)
- Option Symmetry: **95.0000%** consistency
- Graph Reasoning Causal Necessity: confirmed ($T=0$ at 61.00% vs $T=4$ at 89.00%)
- M1 Slot Cosine Similarity: **-0.0682** (< 0.50 target met)
- M3 Write Gate Stability: **0.1873** ($\in [0.10, 0.40]$ target met)
- Checkpoint Deliverables: Load with `strict=True`
- Full Test Suite: **242 passed, 0 failures**

---

## 5. Verification Method
Any team member or orchestrator can independently verify this result using the following commands:

1. **Run Challenger Adversarial Suite**:
   ```powershell
   pytest tests/test_adversarial_m4.py -v -s
   ```
   *Expected Output*: 8 passed, accuracy 89.00%, flip rate 95.00%, drop at T=0 of 28%.

2. **Run Full Test Suite**:
   ```powershell
   pytest -q
   ```
   *Expected Output*: 242 passed, 10 skipped, 0 failures.

3. **Verify Encoding Preservation (M1 Non-Regression)**:
   ```powershell
   python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_4 --out results/iteration_4/encoding_preservation.json
   ```
   *Expected Output*: Inter-slot cosine similarity = -0.0027 (< 0.50 -> PASSED).

4. **Verify Strict Loading of Checkpoints**:
   ```powershell
   python -c "import torch; from src.models.model import ReasoningModel; from src.utils.config import load_config; cfg = load_config('results/iteration_4/config.yaml'); vocab = torch.load('results/iteration_4/vocab.pt', weights_only=False); model = ReasoningModel(cfg.model, vocab, external_config=cfg.external); ckpt = torch.load('results/iteration_4/best.pt', weights_only=False); model.load_state_dict(ckpt['model_state_dict'], strict=True); print('best.pt loaded with strict=True!')"
   ```
