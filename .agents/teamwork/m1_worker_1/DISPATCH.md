## 2026-11-07T23:40:02Z
You are a teamwork_worker subagent implementing Milestone 1 (Iteration 1: Approach A - Entity-Factored Encoder).

### Mandatory First Action
Read the original request file verbatim: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`.
Read the project scope document: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`.
Read the 3 Explorer handoff reports:
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m1_explorer_1\handoff.md`
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m1_explorer_2\handoff.md`
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m1_explorer_3\handoff.md`

### MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

### State Folder & Identity
- Working directory: `c:\Users\user\Desktop\LIMINAL`
- Your state folder: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m1_worker_1`
- Parent conversation ID: `43c3b275-0da8-4375-b8cd-34ade6c2090a`

### Write Ownership & File Boundaries
You own exclusively:
- `src/models/encoder.py`
- `src/models/model.py`
- `src/utils/config.py`
- `tests/test_encoder_routing.py`
- `scripts/diagnose_encoding_preservation.py`
- `results/iteration_1/*` (all files in `results/iteration_1/`)
DO NOT modify any other files in `src/`, `DATA/`, or `results/prosqa_cond_*`.

### Concrete Task Instructions

#### Step 1: Baseline Recording
- Adapt `scripts/diagnose_encoding_preservation.py` to support `--checkpoint` and `--out` flags and to measure off-diagonal pairwise slot cosine similarity.
- Create directory `results/iteration_1/`.
- Run baseline diagnostic against `results/prosqa_cond_B` and save `results/iteration_1/diagnostic_before.json` confirming baseline slot cosine ~0.9985 (inter-slot ~0.9999).

#### Step 2: Implement Approach A in Codebase
Following `m1_explorer_1/handoff.md §4`:
1. In `src/models/encoder.py`:
   - Change `routing: str = "entity"` as default in `Encoder.__init__`.
2. In `src/models/model.py`:
   - Default `self.encoder_routing` to `"entity"`.
   - Enable `relation_edges` by default for graph models (`config.type != "vector"`).
   - Fix the multi-batch batch stride offset bug in `_build_relation_edges` by adding `batch_offset = (torch.arange(B, device=device) * (N * N)).unsqueeze(-1)`.
3. In `src/utils/config.py`:
   - Set `encoder_routing: str = "entity"` and `relation_edges: bool | None = None` in `ModelConfig`.
4. In `tests/test_encoder_routing.py`:
   - In `test_positional_model_has_no_slot_mask`, pass explicit `encoder_routing="positional", relation_edges=False`.
   - Add the multi-batch regression test `test_relation_edges_multi_batch`.

#### Step 5: Run Test Suite
- Run `pytest` to verify 100% pass rate (164+ passed, 0 failures).
- Run `pytest tests/test_encoder_routing.py -v`.

#### Step 4: Training & Model Artifact Generation
- Run benchmark training using `scripts/train_benchmark.py` under strict CPU constraints:
  `python scripts/train_benchmark.py --dataset prosqa --data_dir DATA/PROSQA --condition E --encoder_routing entity --relation_edges --batch_size 16 --latent_slots 8 --latent_dim 32 --reasoning_steps 4 --epochs 10 --lr 0.001 --out results/iteration_1`
  *(Note: If running the full 17,886 samples takes too long, you may use `--max_train_samples 2000` to complete training in ~1-2 minutes while producing clean learned weights)*.
- Ensure all artifacts are present in `results/iteration_1/`:
  `best.pt`, `last.pt`, `vocab.pt`, `config.yaml`, `metrics.json`, `metrics.csv`.

#### Step 5: Post-Training Diagnostic & Target Verification
- Run adapted `scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_1 --out results/iteration_1/diagnostic_after.json`.
- Verify that slot cosine similarity is strictly **< 0.50**.

#### Step 6: Documentation
- Write `results/iteration_1/iteration_report.md` following the template in `m1_explorer_2/handoff.md §4.2`.
- Include executive summary, architectural changes, before vs after table, and verification commands.

### Deliverables
Write your handoff report to `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m1_worker_1\handoff.md` following the Handoff Protocol (Observation, Logic Chain, Caveats, Conclusion, Verification Method).
Keep `progress.md` updated with timestamps.
Send a message to your parent upon completion.
