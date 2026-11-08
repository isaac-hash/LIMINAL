## 2026-11-08T01:16:32Z
You are m3_worker_1 (Approach C Implementation & Training Worker) for Milestone 3 (Iteration 3: Approach C - Anchored Write Gate & Probe).

Working directory: c:\Users\user\Desktop\LIMINAL
Your state folder: c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m3_worker_1\

## MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

## Input Context & Artifacts to Read First
1. `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\ORIGINAL_REQUEST.md`
2. `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\orchestrator\PROJECT.md`
3. `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m3_explorer_1\handoff.md` (detailed formulas for rate penalty, bounded entropy, auxiliary probe, optimizer integration)
4. `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m3_explorer_2\handoff.md` (config, training pipeline, scratch training strategy, CPU constraints)
5. `c:\Users\user\Desktop\LIMINAL\.agents\teamwork\m3_explorer_3\handoff.md` (diagnostics setup, `scripts/diagnose_write_gate.py`, baseline `results/iteration_3/diagnostic_before.json`)

## Scope & Implementation Tasks
1. **Loss Formulation in `src/training/losses.py`**:
   - In `LossComputer`, replace raw L1 write gate sparsity ($L = \lambda \cdot \text{gate\_mean}$) with:
     - Target rate penalty: $L_{\text{rate}} = \lambda_{\text{rate}} \cdot (\bar{g} - r_{\text{target}})^2$ where $r_{\text{target}} = 0.20$, $\lambda_{\text{rate}} = 1.0$ (configurable via config or default). Compute $\bar{g}$ accurately as fractional rate per slot: `info["write_gate"].mean()` (or `info["write_gate_mean"] / num_slots` if gate_mean is slot sum).
     - Bounded binary entropy penalty: $L_{\text{entropy}} = \lambda_{\text{entropy}} \cdot \text{mean}(H(g))$ where $H(g) = -g \log(g + \epsilon) - (1-g) \log(1-g + \epsilon)$ with $\epsilon = 1\text{e-}7$, $\lambda_{\text{entropy}} = 0.01$.
     - Auxiliary workspace prediction probe:
       - When workspace records $W.\text{records}$ and $W.\text{mask}$ are present in `info`:
         Pool active records: $r_{\text{pooled}} = \frac{\sum (W.\text{mask} \odot W.\text{records})}{\max(1, \sum W.\text{mask})}$.
         Linear probe: `self.probe = nn.Linear(record_dim, num_classes)` (or handle probe in LossComputer / model).
         Probe loss: $L_{\text{probe}} = \text{F.cross_entropy}(\text{self.probe}(r_{\text{pooled}}), \text{labels})$. Weight $\lambda_{\text{probe}} = 0.10$.
       - When workspace is empty or disabled, probe loss is 0.0.
   - Deactivate or set raw L1 write sparsity to 0.0 so it does not collapse the gate.
   - Include `loss_rate`, `loss_entropy`, `loss_probe`, and `write_gate_mean` in `breakdown`.
2. **Optimizer & Configuration Updates**:
   - In `src/utils/config.py`: Add config fields for `write_rate_target: float = 0.20`, `write_rate_weight: float = 1.0`, `write_entropy_weight: float = 0.01`, `write_probe_weight: float = 0.1` in `ExternalConfig`, with `write_sparsity_lambda: float = 0.0`.
   - In `src/training/trainer.py`: Ensure `self.optimizer` includes parameters from `self.loss_fn` if it contains trainable parameters (e.g. `probe`):
     ```python
     params = list(self.model.parameters())
     if hasattr(self.loss_fn, "parameters"):
         params += list(self.loss_fn.parameters())
     self.optimizer = torch.optim.Adam(params, lr=config.training.lr, weight_decay=config.training.weight_decay)
     ```
   - Ensure gradient clipping in `Trainer._train_epoch` clips `params`.
3. **Regression & Unit Testing**:
   - Run `pytest` to verify all existing and new unit tests pass cleanly (100% pass rate).
4. **Model Training (Iteration 3)**:
   - Train from scratch with Condition E on `DATA/PROSQA`:
     ```powershell
     python scripts/train_benchmark.py --benchmark prosqa --data_dir DATA/PROSQA --condition E --epochs 10 --batch_size 16 --lr 0.001 --output_dir results/iteration_3
     ```
   - Enforce CPU hardware constraints: `batch_size <= 16`, `num_slots 8-16`, `hidden_dim 32-64`, `reasoning_steps 4-6`.
5. **Diagnostics & Acceptance Target Verification**:
   - Run write gate diagnostic on `results/iteration_3/best.pt`:
     ```powershell
     python scripts/diagnose_write_gate.py --checkpoint results/iteration_3 --data_dir DATA/PROSQA --split test --batch_size 16 --out results/iteration_3/diagnostic_after.json
     ```
   - Target acceptance check: Mean write gate value $\bar{g}$ MUST be in $[0.10, 0.40]$ (target is 0.20).
   - Run non-regression diagnostics:
     - `python scripts/diagnose_encoding_preservation.py --checkpoint results/iteration_3` (must remain < 0.50).
     - `python scripts/diagnose_workspace_intervention.py --checkpoint results/iteration_3` (flip rate must remain > 10.0%).
6. **Artifact Generation & Preservation**:
   - Verify all 9 artifacts exist and are fully populated in `results/iteration_3/`:
     1. `best.pt`
     2. `last.pt`
     3. `vocab.pt`
     4. `config.yaml`
     5. `metrics.json`
     6. `metrics.csv`
     7. `diagnostic_before.json` (preserve the one generated by explorer 3)
     8. `diagnostic_after.json`
     9. `iteration_report.md` (documenting Approach C motivation, mathematical formulation, training dynamics, write gate stabilization from 0.0000 to target in [0.10, 0.40], and non-regression metrics).
   - Ensure `results/iteration_1/`, `results/iteration_2/`, and baseline dirs remain 100% untouched.
