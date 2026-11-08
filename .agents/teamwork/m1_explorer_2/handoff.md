# Exploration Report: Training & Execution Pipeline for Milestone 1 (Iteration 1: Approach A)

## 1. Observation

Direct investigation of the codebase, training scripts, test suites, and hardware environment yields the following direct observations:

### 1.1 Hardware Environment & Constraints
- **Platform**: AMD Ryzen 3 3250U with Radeon Graphics (2 CPU cores, 4 threads), 12GB RAM, Windows OS, Python 3.15.2, PyTorch 2.15.0+cpu (`torch.cuda.is_available() == False`).
- **Computational Constraints (ORIGINAL_REQUEST §R2)**:
  - `batch_size <= 16`
  - `latent_slots` $N \in [8, 16]$
  - `latent_dim` $d \in [32, 64]$
  - `reasoning_steps` $T \in [4, 6]$
- **Empirical CPU Throughput (Measured in Survey 2)**:
  - Batch size 16 forward + backward step: **54.4 ms/step** (~294.2 samples/second).
  - Memory consumption: $\approx 150$ MB RAM (well within 12GB capacity).
  - ProsQA full training set (`DATA/PROSQA/prosqa_train.json`): 17,886 samples $\to$ 1,118 batches/epoch $\to$ ~60.8 s/epoch $\to$ **~10.1 minutes for 10 epochs**.
  - Fast subset training (`--max_train_samples 2000`): 125 batches/epoch $\to$ ~6.8 s/epoch $\to$ **~68 seconds for 10 epochs**.

---

### 1.2 Inspection of `scripts/train_benchmark.py`
The CLI parser and execution workflow in `scripts/train_benchmark.py` (lines 48–82) exposes the following arguments:

1. **`--batch_size` (line 56)**:
   ```python
   parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
   ```
   *Critical Observation*: The default is `32`, which **violates** Requirement R2 (`batch_size <= 16`). Every execution invocation for Milestone 1 must explicitly pass `--batch_size 16`.
2. **`--encoder_routing` (lines 66–67)**:
   ```python
   parser.add_argument("--encoder_routing", default="positional", choices=["positional", "entity", "key"],
                       help="Fact->slot routing. 'entity' keeps a concept in a fixed slot across examples.")
   ```
   Accepts `"entity"`. When set to `"entity"`, `ReasoningModel` instantiates `Encoder(..., routing="entity")`, which evaluates `slot_idx = (facts[..., 1] % self.num_slots).long()`.
3. **`--relation_edges` (lines 68–69)**:
   ```python
   parser.add_argument("--relation_edges", action="store_true",
                       help="Build E_0 from the input relation facts instead of the learned edge prior.")
   ```
   When supplied, `model_cfg.relation_edges = True`, triggering `_build_relation_edges` in `ReasoningModel.forward` to build initial adjacency $E_0 \in \mathbb{R}^{B \times N \times N \times 1}$ directly from relation facts.
4. **`--latent_slots`, `--latent_dim`, `--reasoning_steps` (lines 60–62)**:
   ```python
   parser.add_argument("--latent_slots", type=int, default=8, help="Number of internal latent slots (N).")
   parser.add_argument("--latent_dim", type=int, default=32, help="Dimension per slot (d).")
   parser.add_argument("--reasoning_steps", type=int, default=4, help="Reasoning steps T (graph mode).")
   ```
   Defaults match the minimum CPU constraint bounds ($N=8, d=32, T=4$).
5. **`--condition` (line 53)**:
   `choices=["A", "B", "E"]`.
   - `A`: Internal-only baseline (`external.enabled = False`).
   - `E`: Learned external workspace (`external.enabled = True`, `external.learned_gate = True`).
   - `B`: Always-on external workspace (`external.enabled = True`, `external.learned_gate = False`).
6. **`--out` (line 80)**:
   `parser.add_argument("--out", required=True, help="Checkpoint output directory.")`
   Determines the isolated destination folder for all output artifacts.

---

### 1.3 Checkpoint and Output Isolation Mechanism
In `scripts/train_benchmark.py`:
- Line 90–91:
  ```python
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  ```
- Line 141: `torch.save(vocab, out_dir / "vocab.pt")` saves the built vocabulary.
- Lines 185–191:
  ```python
  with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
      yaml.dump({
          "model": model_cfg.__dict__,
          "external": ext_cfg.__dict__,
          "training": train_cfg.__dict__,
          "seed": args.seed,
      }, f)
  ```
- Lines 170–175: `train_cfg = TrainingConfig(..., checkpoint_dir=str(out_dir))` passes `out_dir` to `Trainer`.

In `src/training/trainer.py`:
- Lines 36–37: `self.checkpoint_dir = Path(config.training.checkpoint_dir)` sets the working directory for all checkpoints.
- Lines 69–71:
  ```python
  stale_csv = self.checkpoint_dir / "metrics.csv"
  if stale_csv.exists():
      stale_csv.unlink()
  ```
  Deletes any stale CSV from a prior crashed run in that folder to avoid corrupted row concatenation.
- Lines 190–215:
  - `last_path = self.checkpoint_dir / "last.pt"` (saved every evaluation epoch).
  - `best_path = self.checkpoint_dir / "best.pt"` (saved whenever `val_acc >= best_val_acc`).
- Lines 218–225: Writes per-epoch progress rows to `self.checkpoint_dir / "metrics.csv"`.
- Lines 228–230: Writes complete epoch log array to `self.checkpoint_dir / "metrics.json"`.

*Key Fact*: All writes are strictly confined to `Path(args.out)`. Passing `--out results/iteration_1` guarantees zero modification to baseline runs (`results/prosqa_cond_B/`, etc.) or future iteration directories (`results/iteration_2/`, etc.).

---

### 1.4 Test Suite & Backwards Compatibility
- Command: `pytest tests/test_encoder_routing.py`
  Result: **23 passed in 7.50s**.
- Observation in `tests/test_encoder_routing.py:314-320`:
  ```python
  def test_positional_model_has_no_slot_mask():
      N = 8
      encoded, fact_mask, vocab = _encode_record()
      model = ReasoningModel(ModelConfig(type="graph", latent_slots=N, latent_dim=16), vocab)
      _, info = model(encoded, fact_mask)
      assert info["A_0"] is None and info["E_0"] is None
  ```
  *Backwards Compatibility Warning*: `ModelConfig.encoder_routing` must continue to default to `"positional"` (or existing tests expecting positional defaults must be respected), while Milestone 1 uses explicit CLI flags `--encoder_routing entity --relation_edges` or explicit `ModelConfig` parameters during training and evaluation.

---

## 2. Logic Chain

1. **Information Bottleneck in Positional Routing**:
   - In ProsQA, premise facts average 257.8 facts per sample.
   - Positional routing (`i % N`) evenly distributes ~32 facts into each slot in list order. Since sentence order is shuffled, all 8 slots converge to the same global centroid.
   - This creates an assigned slot cosine of $0.9985$ and off-diagonal pairwise slot cosine of $0.9999$ in baseline checkpoints (`results/prosqa_cond_B/best.pt`), destroying sample identity.
   - Entity routing (`facts[..., 1] % N`) binds all facts about concept $e$ into slot $e \pmod N$, preserving relational subgraphs.

2. **Compliance with Hardware Constraints**:
   - `scripts/train_benchmark.py` default `batch_size = 32` violates Requirement R2 (`batch_size <= 16`).
   - The training invocation must pass `--batch_size 16`.
   - Slots $N=8$, dimension $d=32$, and reasoning steps $T=4$ meet all constraints while keeping per-step CPU execution under 55 ms.

3. **Choice of Ablation Condition (`--condition E`)**:
   - Requirement R1 outlines a sequential 5-iteration roadmap:
     - Iteration 1: Entity-Factored Encoder
     - Iteration 2: Workspace-Conditioned Readout (fusing external workspace $W$)
     - Iteration 3: Anchored Write Gate (calibrating write gate $g_t$ into external workspace $W$)
   - Both Iteration 2 and Iteration 3 directly modify the external workspace modules.
   - Training Iteration 1 under `--condition E` establishes the active learned external workspace baseline so subsequent iterations build directly on a continuous architecture without changing model types.
   - Alternatively, `--condition A` can serve as an internal-only ablation.

4. **Directory Isolation & Artifact Completeness**:
   - Requirement R1 requires that each iteration and its effects be preserved in `results/iteration_N/` without being overwritten.
   - `train_benchmark.py` and `Trainer` natively isolate all artifacts to `--out`.
   - By creating `results/iteration_1/` and storing checkpoints, metrics, configs, diagnostics, and `iteration_report.md` within it, full immutability is guaranteed.

---

## 3. Caveats

1. **CLI Default vs Explicit Arguments**:
   - Running `python scripts/train_benchmark.py` without arguments uses `batch_size=32`, `encoder_routing=positional`, and `relation_edges=False`. The Worker MUST pass all required flags explicitly.
2. **Dataset Size & Training Time Trade-off**:
   - Training on the full 17,886 ProsQA training samples takes ~10.1 minutes on CPU.
   - Training with `--max_train_samples 2000` takes ~68 seconds on CPU.
   - For Milestone 1, the primary acceptance target is **Slot Cosine Similarity < 0.5** (measured on encoder representations $V_0$), which is an architectural property verified immediately. The Worker should run full training (10 epochs, 17,886 samples) unless orchestrator time limits require capping at e.g. `--max_train_samples 2000`.
3. **`diagnose_encoding_preservation.py` Parameterization**:
   - `scripts/diagnose_encoding_preservation.py` currently hardcodes `results/prosqa_cond_B` as its checkpoint.
   - Explorer 3 / Worker will ensure the diagnostic script evaluates `results/iteration_1/best.pt` with entity routing to log `diagnostic_after.json`.

---

## 4. Conclusion & Concrete Plan for Worker

### 4.1 Target Directory Structure: `results/iteration_1/`
Upon completion of Milestone 1, `results/iteration_1/` must contain:

```
results/iteration_1/
├── best.pt                     # Best validation accuracy checkpoint
├── last.pt                     # Final epoch checkpoint
├── vocab.pt                    # Pickled Vocabulary object
├── config.yaml                 # Active configuration dump
├── metrics.csv                 # Per-epoch CSV metrics log
├── metrics.json                # Complete metrics JSON log
├── diagnostic_before.json      # Baseline diagnostic (< 0.5 target check: 0.9985)
├── diagnostic_after.json       # Post-training diagnostic (< 0.5 target check: < 0.50)
└── iteration_report.md         # Comprehensive Markdown report
```

---

### 4.2 Standard Template for `results/iteration_1/iteration_report.md`

```markdown
# Iteration 1 Report: Entity-Factored Encoder (Approach A)

## 1. Executive Summary
- **Status**: PASSED / COMPLETED
- **Acceptance Criterion**: Slot Cosine Similarity < 0.5
  - Baseline (Condition B): 0.9985 (assigned) / 0.9999 (off-diagonal)
  - Iteration 1 Result: [INSERT VALUE from diagnostic_after.json] (< 0.5)
- **Primary Change**: Replaced positional round-robin modulo scatter (`i % N`) with entity-keyed slot assignment (`facts[..., 1] % N`) and relation edge injection (`relation_edges=True`).

---

## 2. Architectural Changes
1. **Entity-Factored Slot Routing**:
   - In `src/models/encoder.py`, facts are routed to slot `facts[..., 1] % num_slots`. Facts regarding the same entity cluster in the same slot.
2. **Relation Edge Injection**:
   - In `src/models/model.py`, `_build_relation_edges` constructs initial relational adjacency $E_0 \in \mathbb{R}^{B \times N \times N \times 1}$ from explicit relation facts.
3. **Slot Occupancy Masking**:
   - Active slots are tracked via $A_0 = (\text{counts} > 0)$, masking out unassigned slots from message passing.

---

## 3. Experimental Setup & Hyperparameters
- **Device**: CPU (AMD Ryzen 3 3250U, 12GB RAM, Windows)
- **Dataset**: ProsQA (`DATA/PROSQA`)
- **Condition**: E (learned external workspace)
- **Configuration**:
  - `batch_size`: 16 (strictly compliant with <= 16 limit)
  - `latent_slots`: 8
  - `latent_dim`: 32
  - `reasoning_steps`: 4
  - `learning_rate`: 0.001
  - `epochs`: 10
  - `seed`: 42

---

## 4. Training Trajectory
| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|:---:|:---:|:---:|:---:|:---:|
| 0 | ... | ... | ... | ... |
| ... | ... | ... | ... | ... |
| 9 | ... | ... | ... | ... |

*Best Validation Accuracy*: [INSERT]% at Epoch [INSERT]

---

## 5. Before vs. After Comparison
| Metric | Baseline (`results/prosqa_cond_B`) | Iteration 1 (`results/iteration_1`) | Target | Status |
|:---|:---:|:---:|:---:|:---:|
| Assigned Slot Cosine Sim | 0.9985 | [INSERT] | < 0.5 | PASSED |
| Inter-Slot Pairwise Cosine | 0.9999 | [INSERT] | < 0.5 | PASSED |
| Slot Mask Active Ratio | 100% (dense) | [INSERT]% (selective) | Variable | PASSED |
| Train Accuracy | 50.3% | [INSERT]% | N/A | Documented |
| Val Accuracy | 48.0% | [INSERT]% | N/A | Documented |

---

## 6. Verification
To verify this report independently:
```powershell
python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_1
pytest tests/test_encoder_routing.py
```
```

---

### 4.3 Concrete Step-by-Step Execution Plan for the Worker

#### Phase 1: Baseline Recording
1. Ensure `results/iteration_1/` directory is created:
   ```powershell
   mkdir results\iteration_1
   ```
2. Run baseline diagnostic capture and save `diagnostic_before.json` into `results/iteration_1/`:
   ```powershell
   python scripts/diagnose_encoding_preservation.py --out results/iteration_1/diagnostic_before.json
   ```

#### Phase 2: Code Verification
1. Run existing unit test suite to ensure clean initial state:
   ```powershell
   pytest tests/test_encoder_routing.py
   ```

#### Phase 3: Benchmark Training Execution
Execute benchmark training under strict CPU constraints ($B=16, N=8, d=32, T=4$):

```powershell
python scripts/train_benchmark.py `
    --dataset prosqa `
    --data_dir DATA/PROSQA `
    --condition E `
    --encoder_routing entity `
    --relation_edges `
    --batch_size 16 `
    --latent_slots 8 `
    --latent_dim 32 `
    --reasoning_steps 4 `
    --epochs 10 `
    --lr 0.001 `
    --out results/iteration_1
```
*(Note: If faster iteration is requested by orchestrator, add `--max_train_samples 2000`)*.

#### Phase 4: Diagnostic Evaluation & Acceptance Verification
1. Run diagnostic evaluation against `results/iteration_1/best.pt`:
   ```powershell
   python scripts/diagnose_encoding_preservation.py `
       --checkpoint results/iteration_1/best.pt `
       --out results/iteration_1/diagnostic_after.json
   ```
2. Verify that `slot_cosine_similarity < 0.5` is recorded in `diagnostic_after.json`.

#### Phase 5: Documentation & Report Finalization
1. Write `results/iteration_1/iteration_report.md` using the template in §4.2, filling in the exact numbers from `metrics.json` and the diagnostic JSONs.
2. Verify that all 9 required artifacts exist in `results/iteration_1/`.

---

## 5. Verification Method

### 5.1 Training Pipeline Dry-Run Verification
Verify argument parsing and directory initialization without training:
```powershell
python -c "from scripts.train_benchmark import parse_args; print('train_benchmark args importable')"
```

### 5.2 Unit Test Suite Verification
Verify all 23 tests pass:
```powershell
pytest tests/test_encoder_routing.py
```
*Expected*: 23 passed in ~7.5 seconds.

### 5.3 Post-Execution Artifact Inspection
Verify all files are present in `results/iteration_1/`:
```powershell
python -c "import os
expected = ['best.pt', 'last.pt', 'vocab.pt', 'config.yaml', 'metrics.json', 'metrics.csv', 'diagnostic_before.json', 'diagnostic_after.json', 'iteration_report.md']
present = os.listdir('results/iteration_1') if os.path.exists('results/iteration_1') else []
missing = [f for f in expected if f not in present]
print('Missing artifacts:', missing if missing else 'None (Complete!)')
"
```

### 5.4 Invalidation Conditions
- If running `train_benchmark.py` with `--batch_size 16` exceeds 100 ms/step or exceeds 2GB RAM on local CPU, the throughput assumption is invalidated.
- If `ModelConfig.encoder_routing` default change breaks `tests/test_encoder_routing.py`, the non-CLI config strategy is invalidated.
- If `results/iteration_1` modifies or overwrites any file in `results/prosqa_cond_B/` or `results/prosqa_cond_A/`, the isolation guarantee is invalidated.
