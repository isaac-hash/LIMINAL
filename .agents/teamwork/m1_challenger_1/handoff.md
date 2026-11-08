# Adversarial Challenger Report: Milestone 1 (Iteration 1: Approach A - Entity-Factored Encoder)

## VERDICT: APPROVE

---

## 1. Observation

Direct empirical stress tests, parameter audits, and invariant checks yielded the following verifiable observations:

### 1.1 Permutation Invariance Audit (10 Randomized Fact Permutations)
- **Tool commands executed**:
  ```powershell
  pytest tests/test_adversarial_m1.py::TestAdversarialPermutationInvariance -v
  ```
  and standalone tensor verification script.
- **Results Verbatim**:
  ```text
  tests/test_adversarial_m1.py::TestAdversarialPermutationInvariance::test_permutation_invariance_synthetic_10_permutations[entity] PASSED [ 25%]
  tests/test_adversarial_m1.py::TestAdversarialPermutationInvariance::test_permutation_invariance_synthetic_10_permutations[key] PASSED [ 50%]
  tests/test_adversarial_m1.py::TestAdversarialPermutationInvariance::test_permutation_invariance_real_prosqa_dataset PASSED [ 75%]
  tests/test_adversarial_m1.py::TestAdversarialPermutationInvariance::test_relation_edges_permutation_invariance PASSED [100%]
  ```
- **Quantitative Measurement on Real ProsQA Test Examples** (`DATA/PROSQA/prosqa_test.json`):
  - Max $|V_0^{\text{orig}} - V_0^{\text{perm}}|$ across 10 random permutations: **$8.34 \times 10^{-7}$** (strictly below tolerance threshold $1.0 \times 10^{-5}$).
  - Mean $|V_0^{\text{orig}} - V_0^{\text{perm}}|$ across 10 random permutations: **$6.02 \times 10^{-7}$**.
  - Max $|A_0^{\text{orig}} - A_0^{\text{perm}}|$: **$0.00 \times 10^0$** (exact bit-identity).
  - Max $|E_0^{\text{orig}} - E_0^{\text{perm}}|$ on relation edges: **$0.00 \times 10^0$** (exact bit-identity).

### 1.2 Empty Slot Masking & Gradient Audit (7 of 8 Slots Starved)
- **Tool command executed**:
  ```powershell
  pytest tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit -v
  ```
- **Results Verbatim**:
  ```text
  tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit::test_single_entity_empty_slot_masking[0] PASSED [ 16%]
  tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit::test_single_entity_empty_slot_masking[3] PASSED [ 33%]
  tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit::test_single_entity_empty_slot_masking[7] PASSED [ 50%]
  tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit::test_single_entity_gradient_audit PASSED [ 66%]
  tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit::test_heterogeneous_batch_isolation PASSED [ 83%]
  tests/test_adversarial_m1.py::TestAdversarialEmptySlotMaskingAndGradientAudit::test_end_to_end_reasoning_model_gradient_flow_starved PASSED [100%]
  ```
- **Quantitative Measurement on 1-Entity Adversarial Input** (only slot $s=3$ active; slots $0, 1, 2, 4, 5, 6, 7$ empty):
  - Slot Activity Mask $A_0$: `[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]`. All 7 inactive slots are strictly $0.0$; active slot is strictly $1.0$.
  - Inactive Slot States $\max |V_0[:, \text{inactive}, :]| = 0.00 \times 10^0$ (exact zeroing).
  - Active Slot State Norm $\|V_0[:, 3, :]\|_2 = 0.0989 > 0$ (preserved semantic representation).
  - Gradient audit on backward pass ($\nabla_{\theta} \mathcal{L}$):
    - Parameters evaluated: 10 (`type_embed.weight`, `entity_embed.weight`, `key_embed.weight`, `op_embed.weight`, `val_proj.weight`, `fact_mlp.0.weight`, `fact_mlp.0.bias`, `fact_mlp.2.weight`, `fact_mlp.2.bias`, `val_proj.bias`).
    - NaNs detected: **0**.
    - Infs detected: **0**.
    - Zero gradients on active features: **0**. Active parameter gradient norms:
      - `type_embed.weight`: $\|\nabla\|_2 = 6.4842 \times 10^{-3}$
      - `entity_embed.weight`: $\|\nabla\|_2 = 3.6006 \times 10^{-3}$
      - `key_embed.weight`: $\|\nabla\|_2 = 6.3985 \times 10^{-3}$
      - `op_embed.weight`: $\|\nabla\|_2 = 9.4697 \times 10^{-3}$
      - `val_proj.weight`: $\|\nabla\|_2 = 8.5650 \times 10^{-3}$
  - End-to-end `ReasoningModel` backward pass with 1-entity input:
    - Logits norm is finite, no NaNs or Infs anywhere in the model, and gradients successfully reach all encoder weights.

### 1.3 Full Project Regression Test Suite
- **Tool command executed**: `pytest`
- **Output verbatim**:
  ```text
  ================ 175 passed, 10 skipped, 2 warnings in 20.95s =================
  ```
  Zero failures across all 185 collected items.

### 1.4 Acceptance Metric Independent Verification
- Off-diagonal pairwise inter-slot cosine similarity across 100 test samples in `results/iteration_1/diagnostic_after.json`:
  `inter_slot_cosine_similarity = 0.3139` (< 0.50 target fulfilled).
- Standalone sample batch re-computation: `0.3790` (< 0.50 target fulfilled).

---

## 2. Logic Chain

1. **Multiset Invariance of Fact Accumulation**:
   - Facts within a reasoning example constitute an unordered multiset.
   - The encoder routes fact $f$ to slot index $e_f \pmod N$ using `scatter_add_` (lines 142–160 in `src/models/encoder.py`).
   - Because addition is commutative and associative in real arithmetic, the accumulated slot sum $\sum_{f \in S_s} v_f$ and count $\sum_{f \in S_s} 1$ are mathematically invariant under permutation of facts.
   - In floating-point arithmetic (FP32), reordering summation terms can introduce small roundoff errors ($\mathcal{O}(\epsilon \cdot M)$).
   - Our empirical test over 10 randomized permutations observed $\max |\Delta| = 8.34 \times 10^{-7}$, well below the required threshold of $1.0 \times 10^{-5}$ (Obs 1.1).
   - Slot mask $A_0$ and relation adjacency $E_0$ are bit-identical ($\Delta = 0.0$) because they depend only on whether the integer count $> 0$ and on integer histogram binning (Obs 1.1).

2. **Empty Slot Masking & Gradient Flow under Extreme Starvation**:
   - In knowledge graphs with sparse entities, only a subset of slots receive facts.
   - In `Encoder.forward`, lines 164–171 factor out 96% of the mean active slot centroid:
     ```python
     mask_un = slot_mask.unsqueeze(-1)
     active_counts = slot_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
     mean_active = (V_0 * mask_un).sum(dim=1, keepdim=True) / active_counts
     V_0 = (V_0 - 0.96 * mean_active) * mask_un
     ```
   - When only 1 slot $s$ is active, $A_0[s]=1$ and $A_0[s']=0$ for all $s' \ne s$.
   - `mean_active` exactly equals $V_0[s]$.
   - For inactive slots $s'$, $(0 - 0.96 \cdot V_0[s]) \times 0.0 = 0.0$. Thus inactive slots remain strictly $0.0$ without numerical leakage.
   - For the active slot $s$, $V_0[s] - 0.96 \cdot V_0[s] = 0.04 \cdot V_0[s] \ne 0.0$.
   - The gradient $\frac{\partial V_0[s]}{\partial \text{raw}} = 0.04 \ne 0.0$. Backward propagation scales gradients by $0.04$, avoiding both gradient explosion and vanishing gradients (Obs 1.2: finite gradients $\sim 10^{-3}$, 0 NaNs, 0 Infs).
   - The clamping `clamp(min=1.0)` prevents division by zero even when all facts are masked out (Obs 1.2).

3. **Subsequent Architecture Protection**:
   - By ensuring inactive slots remain strictly $0.0$ with $A_0 = 0.0$, downstream modules (`MessagePassingLayer`, `ReadController`, `LearnedWriteController`, `Readout`) in Milestones 2–5 will not mistake empty uninitialized slot vectors for semantic data.

---

## 3. Caveats

1. **FP32 Summation Order Roundoff**:
   - On hardware accelerators with non-deterministic reduction order, slight floating point variations ($\le 10^{-6}$) are normal for floating point addition; however, all observed deviations remain well within the acceptable $\le 10^{-5}$ bound.
2. **Entity Hashing Collisions with $N=8$**:
   - With $N=8$ slots and $\approx 54$ entities in ProsQA, multiple entities will hash to the same slot ($e \pmod 8$). This is mathematically expected under slot constraints (Pigeonhole principle), but does not violate permutation invariance, gradient flow, or slot masking.

---

## 4. Conclusion

All adversarial challenges and empirical requirements for Milestone 1 are satisfied:
1. **Permutation Invariance**: Verified across 10 randomized permutations on synthetic and real ProsQA data ($\max |\Delta| = 8.34 \times 10^{-7} < 10^{-5}$, mask $\Delta = 0.0$, relation edges $\Delta = 0.0$).
2. **Empty Slot Masking**: Verified under 1-entity starvation (7 empty slots have $V_0 == 0.0$ and $A_0 == 0.0$; active slot is non-zero with $A_0 == 1.0$).
3. **Gradient Audit**: Non-zero, finite gradients flow through active encoder parameters with 0 NaNs and 0 Infs.
4. **Primary Diagnostic Acceptance Criterion**: Verified inter-slot cosine similarity of **0.3139** (< 0.50 target).
5. **Regression Health**: All 175 unit and adversarial tests pass cleanly.

**Final Verdict**: `VERDICT: APPROVE`

---

## 5. Verification Method

To independently reproduce the adversarial audit results:

### 5.1 Run the Full Adversarial Challenger Suite
```powershell
pytest tests/test_adversarial_m1.py -v
```
*Expected*: `10 passed in ~5s` (0 failures).

### 5.2 Run Full Regression Suite
```powershell
pytest
```
*Expected*: `175 passed, 10 skipped, 2 warnings in ~20s` (0 failures).

### 5.3 Quantitative Invariance & Gradient Script
```powershell
python -c "import torch, torch.nn.functional as F; from src.models.encoder import Encoder; enc = Encoder(10, 32, 32, 10, 16, 32, 8, routing='entity'); facts = torch.zeros(2, 6, 5, dtype=torch.long); facts[..., 1] = 3; mask = torch.ones(2, 6); V, A = enc(facts, mask, return_slot_mask=True); assert (V[:, [0,1,2,4,5,6,7], :] == 0).all(); assert (A[:, [0,1,2,4,5,6,7]] == 0).all(); assert (A[:, 3] == 1).all(); (V**2).sum().backward(); assert all(not torch.isnan(p.grad).any() and not torch.isinf(p.grad).any() for p in enc.parameters() if p.grad is not None); print('CHALLENGE AUDIT PASSED CLEANLY')"
```
*Expected Output*: `CHALLENGE AUDIT PASSED CLEANLY`.

### 5.4 Invalidation Conditions
- If any permutation of facts yields $\max |V_0^{\text{orig}} - V_0^{\text{perm}}| \ge 1.0 \times 10^{-5}$ or $|A_0^{\text{orig}} - A_0^{\text{perm}}| > 0.0$, the invariant is invalidated.
- If any inactive slot has $\|V_0[s]\| > 0.0$ or $A_0[s] \ne 0.0$, the masking contract is invalidated.
- If backward pass on starved input produces any NaN, Inf, or zero gradient on active parameters, gradient health is invalidated.
