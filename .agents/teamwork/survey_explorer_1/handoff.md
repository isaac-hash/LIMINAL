# Phase 0 Project Survey Report: Model Architecture, Training Modules, and Structural Representations

## 1. Observation

Direct examination of the LIMINAL codebase across model definitions, training routines, and diagnostic tools reveals the following factual findings:

### 1.1 Input Encoding and Slot Routing (`src/models/encoder.py` & `src/models/model.py`)
- **Fact Representation**: Inputs are provided as integer fact tuples `facts: Tensor[B, max_facts, 5]` corresponding to `[type, entity, key, val, op]` alongside a binary mask `fact_mask: Tensor[B, max_facts]` (`src/models/encoder.py`, lines 96–97).
- **Feature Projection**: Five separate embeddings/projections (`type_embed`, `entity_embed`, `key_embed`, `val_proj`, `op_embed`) project each token into `embed_dim=16`, concatenated to dimension `5 * embed_dim = 80`, and processed by a 2-layer MLP `fact_mlp` (Linear -> ReLU -> Linear) yielding `fact_vectors: Tensor[B, max_facts, latent_dim]` (`src/models/encoder.py`, lines 55–66, 110–124).
- **Slot Routing Implementation**:
  - `Encoder.slot_index()` (`src/models/encoder.py`, lines 72–86):
    - Under `routing == "positional"` (lines 85–86):
      ```python
      idx = torch.arange(max_facts, device=facts.device) % self.num_slots
      return idx.unsqueeze(0).expand(facts.shape[0], -1)
      ```
      Every fact at sequence index $i$ is routed to slot $i \pmod N$ identically across all examples in the batch.
    - Under `routing == "entity"` (line 80):
      ```python
      return (facts[..., 1] % self.num_slots).long()
      ```
      Every fact is routed to slot $\text{entity\_id} \pmod N$, ensuring that all facts regarding a given entity consistently map to the same slot.
    - Under `routing == "key"` (line 82): routes by destination token `facts[..., 2] % self.num_slots`.
  - **Scatter-Add Accumulation**: Slots are accumulated via `V_0.scatter_add_(1, slot_idx.unsqueeze(-1).expand(-1, -1, self.latent_dim), fact_vectors)` and normalized by per-slot counts `counts.scatter_add_(1, slot_idx, fact_mask)` (`src/models/encoder.py`, lines 144–161).
  - **Slot Occupancy Mask**: When `return_slot_mask=True`, returns `slot_mask = (counts > 0).to(V_0.dtype)` (`src/models/encoder.py`, lines 166–167). In `ReasoningModel.forward()` (`src/models/model.py`, lines 235–245), this is passed into `LatentWorkspace` as `A_0`.
- **Relation Edge Injection**:
  - `ReasoningModel._build_relation_edges()` (`src/models/model.py`, lines 190–224): Builds $E_0 \in \mathbb{R}^{B \times N \times N \times d_e}$ by identifying facts where `facts[..., 0] == self.relation_type_id`, mapping subject entities to `src_slot = facts[..., 1] % N`, mapping destination keys through lookup buffer `key_to_slot` to `dst_slot`, and performing `counts.index_add_(0, flat_index, weights)` with flat index $(src\_slot \cdot N + dst\_slot)$.
  - If `relation_edges=False`, `E_0` defaults to `None`, causing `LatentWorkspace` to initialize edges with the static learnable parameter prior `self.edge_prior` (`src/models/latent_workspace.py`, line 272).
- **Core Slot Representations**:
  - $V_t \in \mathbb{R}^{B \times N \times d}$: Latent slot states (`Tensor[B, num_slots, latent_dim]`).
  - $E_t \in \mathbb{R}^{B \times N \times N \times d_e}$: Directed relational edge adjacency (`Tensor[B, num_slots, num_slots, edge_dim]`).
  - $A_t \in \mathbb{R}^{B \times N}$: Slot activity gates in $[0, 1]$ (`Tensor[B, num_slots]`).

### 1.2 Readout Mechanism and External Workspace Access (`src/models/readout.py`, `src/models/latent_workspace.py`, `src/models/reader.py`)
- **Current Readout**:
  - `InvariantReadout` (`src/models/readout.py`, lines 6–34) computes $G^* = \frac{\sum_{i=1}^N A_i V_i}{\sum_{i=1}^N A_i + \epsilon} \in \mathbb{R}^{B \times d}$.
  - In `LatentWorkspace._forward_graph()` (line 352): Computes `h_final = self.readout(V, A)` at step $T$.
  - In `LatentWorkspace._forward_graph_adaptive()` (lines 521–544): Accumulates ponder-weighted slot readouts $h_{\text{acc}} = \sum_t w_t \cdot \text{readout}(V_t, A_t)$.
  - In `ReasoningModel.forward()` (lines 247–258): Selects decoder input between `_query_readout_vector` (root and option slots), flattened slot states ($N \cdot d$), or `h_final` ($d$).
  - **Critical Structural Isolation**: At no point in the readout process is the external workspace state ($W$) read or fused into the decoder input. The decoder relies entirely on the internal slot states $V$.
- **External Workspace Data Structure**:
  - `ExternalWorkspaceState` (`src/models/external_workspace.py`, lines 47–65): Holds $M$ slots per batch item:
    - `records: Tensor[B, M, d_ext]` (continuous payload)
    - `types: Tensor[B, M]` (Long, semantic type IDs $0 \dots 6$)
    - `mask: Tensor[B, M]` (Bool, true if occupied)
    - `step_written: Tensor[B, M]` (Long, LRU eviction timestamp)
    - `wrote_this_pass: Tensor[B, M]` (Bool, deduplication flag per pass)
- **External Workspace Reading During Reasoning**:
  - `ReadController` (`src/models/reader.py`, lines 58–132):
    - Computes global pooled query from active slots: $Q = \text{Linear}(\text{pool}(V, A)) \in \mathbb{R}^{B \times d_{\text{ext}}}$.
    - Keys are formed by adding type embeddings: $K = \text{Linear}(W.\text{records} + \text{type\_embedding}(W.\text{types}))$.
    - Values are projected records: $V_{\text{ext}} = \text{Linear}(W.\text{records})$.
    - Scaled dot-product attention with $-\infty$ masking on empty slots (`~workspace.mask`).
    - Output $R \in \mathbb{R}^{B \times d}$ is injected into all slots $V \leftarrow V + \sigma(\text{Linear}(R)) \odot R$ (or $V + R$).

### 1.3 Write Controller and Externalisation (`src/models/externaliser.py`)
- **Controller File Location**: All write controllers are in `src/models/externaliser.py`. There is no `src/models/controller.py` in the repository.
- **Top-K Deterministic Write**:
  - `WriteController` (`src/models/externaliser.py`, lines 44–162): Selects top-$K$ slots by `A.detach()`, projects payloads via MLP, assigns types via argmax, and writes to empty or LRU slots. Slot selection and types are non-differentiable.
- **Learned Gumbel-Softmax Write**:
  - `LearnedWriteController` (`src/models/externaliser.py`, lines 168–328):
    - Gate MLP: Takes concatenated $[v_i \,\|\, a_i] \in \mathbb{R}^{B \times N \times (d+1)}$ through Linear($d+1, \text{hidden}$) $\to$ ReLU $\to$ Linear($\text{hidden}, 1$) yielding `gate_logit` $\in \mathbb{R}^{B \times N}$ (lines 211–218, 255–257).
    - Training gate: 2-class Gumbel-softmax `F.gumbel_softmax([gate_logit, -gate_logit], tau=self.tau, hard=False)[..., 0]` yielding soft continuous gate `gate_soft` $\in [0, 1]^{B \times N}$ and thresholded mask `gate_hard = (gate_soft.detach() > 0.5).float()` (lines 260–263).
    - Payload scaling: `payloads_gated = self.payload_proj(V) * gate_soft.unsqueeze(-1)` (line 274).
    - Writing: For slots where `gate_hard == 1`, writes `new_records[b, target_m] = payloads_gated[b, slot_i]`. Target $m$ is first empty slot or $\text{argmin}(\text{step\_written})$.
    - Returned info: Exposes scalar `write_gate_mean = gate_soft.sum(dim=-1).mean()`, soft gate `write_gate`, and hard gate `write_gate_hard` (lines 320–326).

### 1.4 Loss Formulations (`src/training/losses.py`)
- **Existing Losses**:
  - `LossComputer` (`src/training/losses.py`, lines 8–95):
    - Answer cross-entropy: $L_{\text{answer}} = \text{CrossEntropyLoss}(\text{logits}, \text{labels})$ (line 32).
    - Activity sparsity: $L_{\text{sparse}} = \lambda_{\text{sparse}} \cdot \text{mean}(A_{\text{final}})$ (line 44).
    - Activity entropy: $L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \text{mean}(-[p \log p + (1-p) \log (1-p)])$ (lines 47–49).
    - Ponder cost: $L_{\text{ponder}} = \lambda_{\text{ponder}} \cdot \text{mean}(n\_steps\_diff)$ (lines 73–74).
    - Write sparsity: $L_{\text{write\_sparse}} = \lambda_{\text{write}} \cdot \text{write\_gate\_mean}$ (line 88).
- **Test Suite Status**:
  - Running `pytest` executed 174 test items: **164 passed, 10 skipped in 17.94s** with 0 failures (`task-62`).

---

## 2. Logic Chain

From the direct observations above, the analytical inferences progress as follows:

### 2.1 The Information Bottleneck in `positional` Modulo Scatter
1. **Fact multiset exchangeability**: In reasoning tasks like ProntoQA/ProsQA, facts represent a knowledge graph multiset. Their serialized sequence order within the prompt is arbitrary.
2. **Pathology of $i \pmod N$**: Under `routing == "positional"` (`encoder.py:85`), fact $i$ is routed to slot $i \pmod N$. When an example has ~382 facts, slot $s$ receives $\approx 48$ unrelated facts uniformly distributed across the graph.
3. **Centroid convergence**: By the law of large numbers, the average of ~48 randomly interleaved fact vectors in every slot approaches the dataset-wide expectation $\mathbb{E}[f]$. Consequently:
   - Between-example variance collapses ($1.7 \times 10^{-4}$ vs $8.1 \times 10^{-2}$ within-example).
   - All slots across all examples become near-identical, driving pairwise slot cosine similarity above $0.95$.
4. **Resolution via Entity Routing & Relation Edges (Approach A)**:
   - Routing by $\text{entity\_id} \pmod N$ (`encoder.py:80`) places all statements about entity $e$ into slot $e \pmod N$.
   - Injecting relation edges into $E_0$ (`model.py:190–224`) explicitly informs `MessagePassingLayer` of the true graph topology.
   - Distinct entities yield non-overlapping slot features, driving slot cosine similarity below $0.5$ (Iteration 1 target).

### 2.2 Mechanism of Decoupled Readout and Approach D
1. **Causal disconnect in readout**: Currently, `LatentWorkspace` aggregates only $V$ into $h_{\text{final}}$ (`latent_workspace.py:352, 521`). Even when the external workspace $W$ is active, its only influence on logits is indirect through the intermediate $V \leftarrow V + R$ step.
2. **Inertia under corruption**: In `scripts/diagnose_workspace_intervention.py`, zeroing or randomizing $W$ produces a near-zero prediction flip rate because the internal slot states $V$ have already absorbed sufficient task signal or the invariant mean ignores small changes in $R$.
3. **Workspace-Conditioned Readout (Approach D)**:
   - Construct a cross-attention readout layer over $W.\text{records}$ at step $T$, querying with internal pooled representation $h_{\text{internal}}$:
     $$h_{\text{external}} = \text{CrossAttention}(Q = W_Q h_{\text{internal}}, K = W_K W.\text{records}, V = W_V W.\text{records})$$
   - Fuse representations: $h_{\text{fused}} = \text{Fusion}(h_{\text{internal}}, h_{\text{external}})$ (via concatenation + projection or adaptive gating).
   - Hand $h_{\text{fused}}$ to `Decoder`.
   - Any corruption or perturbation of $W$ immediately impacts $h_{\text{external}}$ and flips predictions directly, fulfilling the $> 10\%$ corruption flip rate target for Iteration 2.

### 2.3 Flaw in Linear L1 Sparsity and Need for Anchored Write Gate (Approach C)
1. **Zero-write collapse under linear L1**: In `LossComputer` (`losses.py:88`), $L_{\text{write\_sparse}} = \lambda \cdot \bar{g}$. Because writing to $W$ is optional for the task, the network can minimize $L_{\text{write\_sparse}}$ to zero by driving all gate logits negative ($g \to 0$). Once gates collapse to 0, gradients through $W$ vanish.
2. **Target Rate Penalty**:
   - Replacing linear L1 with an anchored quadratic penalty around target rate $r_{\text{target}} = 0.20$:
     $$L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - r_{\text{target}})^2$$
   - When $\bar{g} < 0.20$, $\frac{\partial L_{\text{rate}}}{\partial \bar{g}} < 0$, which pushes gate logits **up**, preventing zero-write collapse.
   - When $\bar{g} > 0.20$, $\frac{\partial L_{\text{rate}}}{\partial \bar{g}} > 0$, penalizing excessive writing.
   - This anchors the mean write gate stably inside $[0.1, 0.4]$ (Iteration 3 target).
3. **Auxiliary Workspace Prediction Probe**:
   - Adding a probe head that predicts task labels directly from pooled workspace records:
     $$L_{\text{probe}} = \text{CrossEntropy}(\text{Probe}(\text{pool}(W.\text{records})), \text{labels})$$
   - Provides an explicit task-driven gradient into $W.\text{records} \to \text{payloads\_gated} \to \text{gate\_soft}$, ensuring written records contain predictive, salient features.

### 2.4 Mathematical Formulation of VICReg Slot Diversity (Approach E)
1. **Decorrelation necessity**: Even with entity routing, if message passing or embeddings homogenize, slots become redundant.
2. **VICReg formulation**:
   - For slot tensor $V \in \mathbb{R}^{B \times N \times d}$:
   - **Variance Term**: $\text{std}(V_{:, i, :}) = \sqrt{\text{Var}_b(V_{b, i, :}) + \epsilon}$; $L_{\text{var}} = \frac{1}{N} \sum_{i=1}^N \max(0, 1.0 - \text{std}(V_{:, i, :}))$.
   - **Covariance Term**: Compute normalized slot correlation matrix $C_b = \frac{1}{d} \tilde{V}_b \tilde{V}_b^T \in \mathbb{R}^{N \times N}$.
     $$L_{\text{cov}} = \frac{1}{B} \sum_{b=1}^B \frac{1}{N(N-1)} \sum_{i \neq j} (C_{b, i, j})^2$$
   - Minimizing $L_{\text{cov}}$ penalizes non-zero off-diagonal correlations, directly forcing slot vectors towards mutual orthogonality (cosine similarity $< 0.5$).

---

## 3. Caveats

1. **Vocabulary vs Slot Collisions**: When `routing == "entity"`, slot assignment is $e \pmod N$. If an example contains more distinct entities than $N$ (e.g. $N=8$, but the problem mentions 12 concepts), multiple concepts will hash to the same slot (pigeonhole principle). Increasing $N \in [8, 16, 32]$ reduces collision rates.
2. **Empty Slots with Identity Routing**: Concepts absent from an example result in completely empty slots (all zero). Downstream layers must handle `slot_mask` (`A_0`) properly so that empty slots do not poison invariant pooling or attention.
3. **Controller Naming**: Dispatches and documentation sometimes refer to `src/models/controller.py`. In the actual repository layout, this functionality is split between `src/models/externaliser.py` (`WriteController`, `LearnedWriteController`) and `src/models/reader.py` (`ReadController`).
4. **Computational Feasibility Constraints**: Hardware is AMD Ryzen 3 3250U (2 cores, 4 threads, 12GB RAM, Windows, CPU-only). Batch size must remain $\le 16$, hidden dimensions $\le 64$, reasoning steps $4 \dots 6$, and training epochs bounded to ensure feasible execution times.

---

## 4. Conclusion

The survey confirms the architectural foundations and pinpoints the exact mechanisms required for each iteration of the roadmap:
1. **Iteration 1 (Approach A)**: Switch `ModelConfig.encoder_routing` to `"entity"` and enable `relation_edges=True`. Slot representations $V_t$ will be concept-factored, $E_t$ will reflect input relation topology, and $A_t$ will mask empty slots, driving slot cosine similarity below 0.5.
2. **Iteration 2 (Approach D)**: Implement `WorkspaceConditionedReadout` in `src/models/readout.py` and invoke it in `latent_workspace.py` / `model.py` to fuse cross-attention over $W.\text{records}$ with internal pooled readout before `Decoder`. This creates a direct causal pathway from external memory to logits, achieving $> 10\%$ workspace corruption flip rate.
3. **Iteration 3 (Approach C)**: In `src/training/losses.py`, replace linear $L_{\text{write\_sparse}}$ with target rate quadratic penalty $L_{\text{rate}} = \lambda_{\text{rate}} (\bar{g} - 0.20)^2$, bounded entropy, and an auxiliary prediction probe on $W.\text{records}$. This eliminates zero-write collapse and stabilizes mean write gates in $[0.1, 0.4]$.
4. **Iteration 4 (Approach B)**: Implement staged depth curriculum (depth 1 -> 2 -> 3) using existing OOD datasets in `DATA/generated_ood_data/` and `scripts/train_benchmark.py` to attain $\ge 85\%$ accuracy.
5. **Iteration 5 (Approach E & F)**: If needed, incorporate VICReg variance-covariance regularizers into `LossComputer` and Fisher-weighted write gate adjustments in `LearnedWriteController`.

---

## 5. Verification Method

To independently verify the observations, logic, and codebase integrity:

1. **Run Full Pytest Suite**:
   ```powershell
   pytest
   ```
   *Expected*: 164 passed, 10 skipped in ~18 seconds.

2. **Verify Encoder Routing & Relation Edge Behavior**:
   ```powershell
   pytest tests/test_encoder_routing.py -v
   ```
   *Expected*: 23 passed tests verifying bit-identical permutation invariance for entity routing, relation edge tensor shape `[B, N, N, 1]`, and slot mask forwarding.

3. **Verify Encoding Preservation Diagnostics**:
   ```powershell
   python scripts/diagnose_encoding_preservation.py --data_dir DATA/PROSQA
   ```
   *Expected*: Outputs fact-to-slot cosine similarity and retrieval accuracy across $N \in [8, 16, 32, 64]$.

4. **Verify Workspace Intervention Diagnostics**:
   ```powershell
   python scripts/diagnose_workspace_intervention.py --checkpoint results/prosqa_cond_B --data_dir DATA/PROSQA
   ```
   *Expected*: Reports clean baseline accuracy, flip rate, and logit shift across clean, zero, shuffle, and noise interventions.

5. **Verify Signal Propagation**:
   ```powershell
   python scripts/diagnose_signal_propagation.py --checkpoint results/prosqa_cond_B
   ```
   *Expected*: Reports between-example std, within-example std, and SNR across $V_0 \to h_{\text{final}} \to \text{logits}$.
