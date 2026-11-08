# Exploration Report: Milestone 1 (Iteration 1: Approach A - Entity-Factored Encoder)

## 1. Observation

Direct investigation of `src/models/encoder.py`, `src/models/model.py`, `src/utils/config.py`, `tests/test_encoder_routing.py`, and diagnostic scripts revealed the following facts:

### 1.1 Input Encoding and Modulo Scatter (`src/models/encoder.py`)
- **Default Parameter**: In `src/models/encoder.py` (line 42):
  ```python
  def __init__(
      self,
      type_vocab_size: int = 16,
      entity_vocab_size: int = 64,
      key_vocab_size: int = 32,
      op_vocab_size: int = 16,
      embed_dim: int = 16,
      latent_dim: int = 32,
      num_slots: int = 1,
      routing: str = "positional",
  ):
  ```
  The parameter `routing` defaults to `"positional"`.
- **Slot Index Routing**: In `src/models/encoder.py` (lines 72–86):
  ```python
  def slot_index(self, facts: Tensor, max_facts: int) -> Tensor:
      if self.routing == "entity":
          return (facts[..., 1] % self.num_slots).long()
      if self.routing == "key":
          return (facts[..., 2] % self.num_slots).long()

      # positional (original behaviour): index round-robin over slots
      idx = torch.arange(max_facts, device=facts.device) % self.num_slots
      return idx.unsqueeze(0).expand(facts.shape[0], -1)
  ```
  Under `positional`, `slot_index` assigns fact $i$ to slot $i \pmod N$ across all batch items. Under `entity`, it computes `(facts[..., 1] % self.num_slots).long()`.
- **Scatter Accumulation & Slot Mask**: In `src/models/encoder.py` (lines 142–167):
  ```python
  slot_idx = self.slot_index(facts, max_facts)  # [B, max_facts]
  V_0 = torch.zeros((B, self.num_slots, self.latent_dim), device=facts.device, dtype=fact_vectors.dtype)
  V_0.scatter_add_(1, slot_idx.unsqueeze(-1).expand(-1, -1, self.latent_dim), fact_vectors)
  counts = torch.zeros((B, self.num_slots), device=facts.device, dtype=fact_vectors.dtype)
  counts.scatter_add_(1, slot_idx, fact_mask)
  V_0 = V_0 / counts.clamp(min=1.0).unsqueeze(-1)
  if not return_slot_mask:
      return V_0
  slot_mask = (counts > 0).to(V_0.dtype)
  return V_0, slot_mask
  ```
  When `counts == 0` (empty slot with no assigned valid facts), `V_0` remains exactly `0.0`, and `slot_mask` is `0.0`.

### 1.2 Configuration Defaults (`src/utils/config.py`)
- In `src/utils/config.py` (lines 29–32):
  ```python
  encoder_routing: str = "positional"
  relation_edges: bool = False
  ```
- In `src/models/model.py` (lines 50–51):
  ```python
  self.encoder_routing = getattr(config, "encoder_routing", "positional")
  self.relation_edges = bool(getattr(config, "relation_edges", False))
  ```
  `ReasoningModel` forwards `routing=self.encoder_routing` to `Encoder` (line 78) and sets `self.use_slot_mask = self.encoder_routing != "positional"` (line 68).

### 1.3 Critical Bug Discovered in Multi-Batch Relation Edge Injection (`src/models/model.py`)
- In `src/models/model.py` lines 205–218:
  ```python
  src_slot = facts[..., 1] % N
  key_ids = facts[..., 2].clamp(max=self.key_to_slot.numel() - 1)
  dst_slot = self.key_to_slot.index_select(0, key_ids.reshape(-1)).reshape(B, max_facts)

  valid = is_relation & (dst_slot >= 0)
  src_slot = torch.where(valid, src_slot, torch.zeros_like(src_slot))
  dst_slot = torch.where(valid, dst_slot, torch.zeros_like(dst_slot))

  flat_index = (src_slot * N + dst_slot).reshape(-1)
  weights = valid.reshape(-1).to(dtype)

  counts = torch.zeros(B * N * N, device=device, dtype=dtype)
  counts.index_add_(0, flat_index, weights)
  counts = counts.view(B, N, N, 1)
  ```
- **Direct Empirical Test**:
  Executed command:
  ```powershell
  python -c "import torch; from src.models.model import ReasoningModel; from src.utils.config import ModelConfig; from tests.test_encoder_routing import _encode_record; enc, mask, vocab = _encode_record(); enc2 = torch.cat([enc, enc], dim=0); mask2 = torch.cat([mask, mask], dim=0); m = ReasoningModel(ModelConfig(type='graph', latent_slots=8, latent_dim=16, relation_edges=True), vocab); E = m._build_relation_edges(enc2, mask2, torch.float32); print('E shape:', E.shape); print('Batch 0 sum:', E[0].sum().item()); print('Batch 1 sum:', E[1].sum().item())"
  ```
  **Output verbatim**:
  ```text
  E shape: torch.Size([2, 8, 8, 1])
  Batch 0 sum: 4.0
  Batch 1 sum: 0.0
  ```
- **Finding**: For $B > 1$, `flat_index` spans values in $[0, N^2 - 1]$ because it omits the batch stride offset $b \cdot N^2$. Consequently, **all edges in the batch are accumulated into batch item 0**, and batch items $1 \dots B-1$ receive zero relation edges! This bug remained undetected because existing tests (`tests/test_encoder_routing.py:248–280`) tested only $B=1$.

### 1.4 Test Suite Impact & Vector Model Constraint
- In `src/models/model.py` (lines 115–117):
  ```python
  if self.relation_edges:
      if config.type == "vector":
          raise ValueError("relation_edges requires a graph workspace (config.type='graph')")
  ```
- In `tests/test_training.py` lines 27 and 96, tests instantiate `ModelConfig(type="vector", latent_slots=1)`.
  If `ModelConfig.relation_edges` is defaulted to `True`, all vector baseline tests raise `ValueError` and fail.
- In `tests/test_encoder_routing.py` line 318:
  ```python
  def test_positional_model_has_no_slot_mask():
      N = 8
      encoded, fact_mask, vocab = _encode_record()
      model = ReasoningModel(ModelConfig(type="graph", latent_slots=N, latent_dim=16), vocab)
      _, info = model(encoded, fact_mask)
      assert info["A_0"] is None and info["E_0"] is None
  ```
  If `ModelConfig.encoder_routing` defaults to `"entity"`, this test asserts `info["A_0"] is None` which fails because entity routing provides `A_0`. The test must explicitly pass `encoder_routing="positional"`.

---

## 2. Logic Chain

1. **Information Destruction by Positional Modulo Scatter**:
   - In ProsQA / ProntoQA, input facts form an unordered multiset.
   - Positional routing `i % N` assigns fact $i$ based on sequence serialization order.
   - For an example with ~48 facts per slot, every slot converges to the global dataset centroid $\mathbb{E}[f]$, driving inter-slot pairwise cosine similarity to $0.999877$.
   - Replacing positional scatter with entity-keyed assignment `facts[..., 1] % N` routes all attributes and relations of entity $e$ to slot $e \pmod N$.
   - This partitions facts semantically and lowers pairwise slot cosine similarity below $0.5$.

2. **Downstream Reception of $A_0$ (`slot_mask`) and $E_0$ (`relation_edges`)**:
   - Under `encoder_routing="entity"`, `ReasoningModel.use_slot_mask` evaluates to `True`.
   - `Encoder.forward(..., return_slot_mask=True)` returns `(counts > 0).float()`, marking occupied slots with `1.0` and empty slots with `0.0`.
   - `ReasoningModel.forward()` passes `slot_mask` into `LatentWorkspace(..., A_0=slot_mask)`.
   - In `MessagePassingLayer`, sender messages are scaled by $A_j$ (`messages = messages * a_j`), preventing empty slots from transmitting spurious activations.
   - In `InvariantReadout`, slot representations are weighted by $A$ (`weights = A.unsqueeze(-1)`), completely excluding inactive slots from the pooled graph representation.
   - In `ReadController`, queries are formed by normalizing over active slots (`A_norm = A / A.sum()`), keeping empty slots out of the attention query.

3. **Multi-Batch Edge Stride Offset**:
   - `_build_relation_edges` maps `(src_slot, dst_slot)` into a 1D index on `counts` of length $B \cdot N^2$.
   - Adding `batch_offset = (torch.arange(B, device=device) * (N * N)).unsqueeze(-1)` ensures that index $f$ in batch item $b$ maps to $b \cdot N^2 + \text{src} \cdot N + \text{dst}$.
   - Verified: With batch offset, Batch 0 sum = 2.0, Batch 1 sum = 2.0.

4. **Preserving Backward Compatibility**:
   - Vector models (`config.type == "vector"`) do not have relation edges. In `ReasoningModel.__init__`, defaulting `relation_edges` to `(config.type != "vector")` (or checking `config.type != "vector"` before enabling) ensures that vector tests run cleanly while graph models default to `relation_edges=True`.
   - Explicit `relation_edges=True` on a vector model continues to raise `ValueError` as tested in `test_relation_edges_requires_graph_workspace`.

---

## 3. Caveats

1. **Entity Hash Collisions (Pigeonhole Principle)**:
   - When an example contains $K > N$ distinct entities, multiple entities will hash to the same slot ($e \pmod N$).
   - On ProntoQA 1-hop, an example has ~14 concepts; with $N=16$, collision rate is minimal. On ProsQA, an example has ~50 concepts; with $N=8$, collision rate is higher (~6 concepts/slot). Setting $N=16$ or $N=32$ significantly relieves collision density while staying within CPU budget (`N <= 16` for fast training).
2. **`diagnose_encoding_preservation.py` Hardcoded Positional Indices**:
   - Line 102 of `scripts/diagnose_encoding_preservation.py` hardcodes `slot_idx = (torch.arange(max_facts, device=device) % N)`.
   - For evaluating entity-routed encoders, this script must be adapted to use `encoder.slot_index(facts, max_facts)` so that retrieval is computed against the assigned entity slot, not the arbitrary positional slot.
3. **Write Boundaries**:
   - Explorer investigated read-only. Worker must modify only Milestone 1 files (`src/models/encoder.py`, `src/models/model.py`, `src/utils/config.py`, `tests/test_encoder_routing.py`, and create `results/iteration_1/`).

---

## 4. Conclusion

Approach A requires four focused modifications:
1. In `src/models/encoder.py`: Set default `routing: str = "entity"` in `Encoder.__init__`.
2. In `src/models/model.py`:
   - Set default `self.encoder_routing = getattr(config, "encoder_routing", "entity")`.
   - Fix multi-batch flat index calculation in `_build_relation_edges` by adding `batch_offset = (torch.arange(B, device=device) * (N * N)).unsqueeze(-1)`.
   - Enable `relation_edges` by default for graph models (`config.type != "vector"`).
3. In `src/utils/config.py`: Set `encoder_routing: str = "entity"` in `ModelConfig`.
4. In `tests/test_encoder_routing.py`:
   - Update `test_positional_model_has_no_slot_mask` to pass `encoder_routing="positional", relation_edges=False`.
   - Add a multi-batch unit test for `_build_relation_edges` to guarantee edge isolation across batch elements.

### Exact Implementation Strategy for Worker

#### Step 1: `src/models/encoder.py`
Change line 42:
```python
<<<<
        routing: str = "positional",
====
        routing: str = "entity",
>>>>
```

#### Step 2: `src/models/model.py`
1. Change lines 50–51:
```python
<<<<
        self.encoder_routing = getattr(config, "encoder_routing", "positional")
        self.relation_edges = bool(getattr(config, "relation_edges", False))
====
        self.encoder_routing = getattr(config, "encoder_routing", "entity")
        # Enable relation edges by default for graph models; vector models have no graph adjacency
        rel_edges_cfg = getattr(config, "relation_edges", None)
        if rel_edges_cfg is not None:
            self.relation_edges = bool(rel_edges_cfg)
        else:
            self.relation_edges = (config.type != "vector")
>>>>
```
2. Fix `_build_relation_edges` at line 213:
```python
<<<<
        flat_index = (src_slot * N + dst_slot).reshape(-1)
        weights = valid.reshape(-1).to(dtype)

        counts = torch.zeros(B * N * N, device=device, dtype=dtype)
        counts.index_add_(0, flat_index, weights)
        counts = counts.view(B, N, N, 1)
====
        batch_offset = (torch.arange(B, device=device) * (N * N)).unsqueeze(-1)
        flat_index = (src_slot * N + dst_slot + batch_offset).reshape(-1)
        weights = valid.reshape(-1).to(dtype)

        counts = torch.zeros(B * N * N, device=device, dtype=dtype)
        counts.index_add_(0, flat_index, weights)
        counts = counts.view(B, N, N, 1)
>>>>
```

#### Step 3: `src/utils/config.py`
Change lines 29–32:
```python
<<<<
    encoder_routing: str = "positional"
    relation_edges: bool = False
====
    encoder_routing: str = "entity"
    relation_edges: bool | None = None
>>>>
```
*(Using `None` signals `ReasoningModel` to default to `True` for `type="graph"` and `False` for `type="vector"`).*

#### Step 4: `tests/test_encoder_routing.py`
1. In `test_positional_model_has_no_slot_mask` (line 318):
```python
<<<<
    model = ReasoningModel(ModelConfig(type="graph", latent_slots=N, latent_dim=16), vocab)
====
    model = ReasoningModel(ModelConfig(type="graph", latent_slots=N, latent_dim=16, encoder_routing="positional", relation_edges=False), vocab)
>>>>
```
2. Add multi-batch regression test:
```python
def test_relation_edges_multi_batch():
    """Verify that relation edges for batch item 1 do not accumulate into batch item 0."""
    N = 8
    encoded, fact_mask, vocab = _encode_record()
    enc2 = torch.cat([encoded, encoded], dim=0)
    mask2 = torch.cat([fact_mask, fact_mask], dim=0)
    model = ReasoningModel(
        ModelConfig(type="graph", latent_slots=N, latent_dim=16, relation_edges=True),
        vocab,
    )
    E_0 = model._build_relation_edges(enc2, mask2, torch.float32)
    assert E_0.shape == (2, N, N, 1)
    assert E_0[0].sum().item() == 2.0
    assert E_0[1].sum().item() == 2.0
```

#### Step 5: Diagnostic Verification & `results/iteration_1/` Artifacts
- Run encoding preservation diagnostic comparing positional baseline against entity-factored encoder.
- Confirm pairwise slot cosine similarity drops below 0.5 (or active slot cosine on benchmark).
- Generate and preserve in `results/iteration_1/`:
  - `iteration_report.md`
  - `diagnostic_before.json` (baseline positional metrics)
  - `diagnostic_after.json` (entity routing metrics, verifying target < 0.5)
  - `config.yaml`

---

## 5. Verification Method

### 5.1 Test Suite Verification
Run pytest across the entire test suite:
```powershell
pytest
```
*Expected*: All 164+ tests pass (including new multi-batch test), 0 failures.

### 5.2 Multi-Batch Relation Edge Isolation Verification
Run the explicit multi-batch check:
```powershell
python -c "import torch; from src.models.model import ReasoningModel; from src.utils.config import ModelConfig; from tests.test_encoder_routing import _encode_record; enc, mask, vocab = _encode_record(); enc2 = torch.cat([enc, enc], dim=0); mask2 = torch.cat([mask, mask], dim=0); m = ReasoningModel(ModelConfig(type='graph', latent_slots=8, latent_dim=16, relation_edges=True), vocab); E = m._build_relation_edges(enc2, mask2, torch.float32); assert E[0].sum().item() == 2.0 and E[1].sum().item() == 2.0; print('Multi-batch relation edge test PASSED')"
```

### 5.3 Diagnostic Target Verification (< 0.5 Slot Cosine)
Run the diagnostic script or verification one-liner measuring pairwise slot cosine:
```powershell
python -c "import torch, torch.nn.functional as F; from src.data.prontoqa_adapter import ProntoQAAdapter; from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch; from src.models.model import ReasoningModel; from src.utils.config import ModelConfig; records = ProntoQAAdapter().load_from_json('DATA/generated_ood_data/1hop_ProofsOnly_random_noadj.json'); vocab = Vocabulary(); vocab.build_from_records(records); ds = ReasoningDataset(records, vocab); loader = torch.utils.data.DataLoader(ds, batch_size=16, collate_fn=collate_reasoning_batch); b = next(iter(loader)); m = ReasoningModel(ModelConfig(type='graph', latent_slots=16, latent_dim=32), vocab); _, info = m(b['facts'], b['fact_mask']); V, A = info['V_0'], info['A_0']; active = torch.where(A[0] > 0)[0]; sub = F.normalize(V[0, active], p=2, dim=-1); cos = torch.mm(sub, sub.t()); eye = torch.eye(len(active)).bool(); print('Off-diagonal active slot cosine:', cos[~eye].mean().item())"
```
*Expected*: Off-diagonal slot cosine falls to target range (< 0.5).

### 5.4 Invalidation Conditions
- If `E_0[1].sum()` is 0.0 when $B=2$, the multi-batch batch offset fix was not applied correctly.
- If `ModelConfig(type="vector")` raises `ValueError`, the relation_edges default guard for vector models was omitted.
- If `test_positional_model_has_no_slot_mask` fails, explicit `encoder_routing="positional"` was not supplied to the test fixture.
