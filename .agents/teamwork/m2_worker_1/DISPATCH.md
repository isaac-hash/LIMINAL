## 2026-11-08T00:24:53Z
You are a teamwork_worker subagent implementing Milestone 2 (Iteration 2: Approach D - Workspace-Conditioned Readout).

### Mandatory First Action
Read the original request file verbatim: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`.
Read the project scope document: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`.
Read the 3 M2 Explorer handoff reports:
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m2_explorer_1\handoff.md`
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m2_explorer_2\handoff.md`
- `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m2_explorer_3\handoff.md`

### MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

### State Folder & Identity
- Working directory: `c:\Users\user\Desktop\LIMINAL`
- Your state folder: `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m2_worker_1`
- Parent conversation ID: `43c3b275-0da8-4375-b8cd-34ade6c2090a`

### Write Ownership & File Boundaries
You own exclusively:
- `src/models/readout.py`
- `src/models/latent_workspace.py`
- `src/models/model.py`
- `scripts/diagnose_workspace_intervention.py`
- `results/iteration_2/*` (all files in `results/iteration_2/`)
DO NOT modify any files in `results/iteration_1/`, `results/prosqa_cond_*`, or `src/models/encoder.py`.

### Concrete Task Instructions

#### Step 1: Baseline Recording
- Adapt `scripts/diagnose_workspace_intervention.py` to support `--checkpoint`, `--out`, `--data_dir`, and to measure causal interventions (zero, shuffle, noise, block_read) across 500 test samples.
- Create directory `results/iteration_2/`.
- Run baseline diagnostic against `results/iteration_1` and save `results/iteration_2/diagnostic_before.json` confirming baseline flip rate = 0.0%.

#### Step 2: Implement Approach D (Workspace-Conditioned Readout)
Following `m2_explorer_1/handoff.md §4`:
1. In `src/models/readout.py`:
   - Implement `WorkspaceConditionedReadout`:
     - Pools internal slots $V, A$ via `InvariantReadout`.
     - When external workspace state is provided and active, cross-attends over external records $W.\text{records}$ with mask $W.\text{mask}$.
     - Fuses internal representation with external context representation into $h_{\text{fused}} \in \mathbb{R}^{B \times d}$.
     - Safe fallback to internal representation if external workspace is absent, disabled, or completely unmasked.
2. In `src/models/latent_workspace.py`:
   - Instantiate `WorkspaceConditionedReadout` when external workspace is enabled.
   - In forward pass, pass external workspace records and mask to the readout to produce $h_{\text{final}}$.
3. In `src/models/model.py`:
   - Ensure `ReasoningModel.forward` passes external workspace state through to readout and delivers $h_{\text{final}}$ to the decoder.

#### Step 3: Run Test Suite
- Run `pytest` to verify 100% pass rate (180+ tests, 0 failures).

#### Step 4: Training & Model Artifact Generation
- Run benchmark training using `scripts/train_benchmark.py` under strict CPU constraints:
  ```powershell
  python scripts/train_benchmark.py --dataset prosqa --data_dir DATA/PROSQA --condition E --encoder_routing entity --relation_edges --batch_size 16 --latent_slots 8 --latent_dim 32 --reasoning_steps 4 --epochs 10 --lr 0.001 --max_train_samples 2000 --out results/iteration_2
  ```
- Ensure all artifacts exist in `results/iteration_2/`:
  `best.pt`, `last.pt`, `vocab.pt`, `config.yaml`, `metrics.json`, `metrics.csv`.

#### Step 5: Post-Training Diagnostic & Target Verification
- Run adapted `scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_2 --out results/iteration_2/diagnostic_after.json`.
- Verify that workspace corruption flip rate strictly exceeds **10.0%**.

#### Step 6: Documentation
- Write `results/iteration_2/iteration_report.md` following the template in `m2_explorer_2/handoff.md`.
- Include executive summary, architectural changes, before vs after table, and verification commands.

### Deliverables
Write your handoff report to `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m2_worker_1\handoff.md` following the Handoff Protocol.
Keep `progress.md` updated with timestamps.
Send a message to your parent upon completion.
