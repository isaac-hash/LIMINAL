# Codebase map: LIMINAL
_765 files · ~21348.9k tokens of source in scope · this map ≈ 8.6k tokens (0% of reading everything)_

## How to use this map
- Use it for orientation, then open only the files the task needs. Grep for specifics instead of reading whole directories.
- Symbols and import edges are heuristic (regex/AST, static imports only). Verify by reading a file before making claims about it.
- Zoom in with `--focus <subdir>`; raise detail with `--budget N`.

## Purpose (from README)
> *"Don't just use latent space to represent the answer. Make the latent space itself the place where the computation happens."*

## Languages
- JSON: 259 files, ~20566.0k tok (96%)
- Python: 185 files, ~383.2k tok (1%)
- Markdown: 252 files, ~379.1k tok (1%)
- YAML: 68 files, ~20.5k tok (0%)
- TOML: 1 file, ~127 tok (0%)

## Build/deps manifests
- `pyproject.toml` (python): liminal — 4 deps; frameworks: PyTorch, NumPy

## Entry points (heuristic)
- agent-scripts/map_codebase.py — Build a compact, token-budgeted map of a codebase for an LLM agent.
- scripts/ablate_zero_write.py — Zero-Write Ablation & Slot-Corruption Causal Test.
- scripts/analyze_activity.py — Phase 2B: Activity Gate Analysis Script.
- scripts/analyze_demand_sensitivity.py — Demand-Sensitivity Analysis (LM-Transition Condition 4).
- scripts/analyze_gate_variance.py — Within-Turn Gate Variance Analysis.
- scripts/analyze_per_turn_ablation.py — Per-Turn Workspace Ablation (Condition 2 gap).
- scripts/analyze_persistence.py — Phase 4 — Persistence Analysis Script.
- scripts/analyze_resolution.py — Phase 3 — Resolution Analysis Script.
- scripts/analyze_selectivity.py — Phase 7 — Selectivity Analysis & Verification Runner.
- scripts/analyze_three_way_demand.py — Three-Way Demand-Sensitivity Analysis with Bootstrap CIs.

## Structure
```
DATA/ — 82 files, ~20219.2k tok, mostly JSON
  generated_ood_data/ — 79 files, ~12157.3k tok, mostly JSON
  PROSQA/ — 3 files, ~8061.9k tok, mostly JSON
results/ — 238 files, ~381.3k tok, mostly JSON
  external_coupling/ — 37 files, ~33.9k tok, mostly JSON
  validation/ — 66 files, ~24.1k tok, mostly JSON
  progression/ — 27 files, ~18.0k tok, mostly YAML
  fair_hard_n3/ — 1 file, ~16.4k tok, mostly JSON
  fair_hard_n3_lam005/ — 1 file, ~16.3k tok, mostly JSON
  fair_hard_n8/ — 1 file, ~16.3k tok, mostly JSON
  fair_hard_n3_lam002/ — 1 file, ~16.3k tok, mostly JSON
  fair_hard_n3_lam001/ — 1 file, ~16.3k tok, mostly JSON
  fair_hard_n8_lam005/ — 1 file, ~16.3k tok, mostly JSON
  fair_hard_n8_lam001/ — 1 file, ~16.2k tok, mostly JSON
  capacity_starvation_seed43/ — 1 file, ~16.1k tok, mostly JSON
  capacity_starvation/ — 1 file, ~16.1k tok, mostly JSON
  … +36 more dirs
.agents/ — 281 files, ~316.4k tok, mostly Markdown
  teamwork/ — 279 files, ~307.3k tok, mostly Markdown
  skills/ — 2 files, ~9.1k tok, mostly Markdown
scripts/ — 43 files, ~154.6k tok, mostly Python
src/ — 42 files, ~88.7k tok, mostly Python
  data/ — 10 files, ~33.2k tok, mostly Python
  models/ — 15 files, ~26.9k tok, mostly Python
  evaluation/ — 7 files, ~16.5k tok, mostly Python
  training/ — 5 files, ~8.2k tok, mostly Python
  utils/ — 4 files, ~3.9k tok, mostly Python
tests/ — 21 files, ~65.1k tok, mostly Python
configs/ — 27 files, ~11.4k tok, mostly YAML
  experiments/ — 18 files, ~9.4k tok, mostly YAML
  baselines/ — 2 files, ~178 tok, mostly YAML
agent-scripts/ — 1 file, ~8.1k tok, mostly Python
LIMINAL_results/ — 2 files, ~261 tok, mostly JSON
  phase_7_selectivity/ — 1 file, ~155 tok, mostly JSON
  phase_4_persistence/ — 1 file, ~106 tok, mostly JSON
notebooks/ — 2 files, ~260 tok, mostly JSON
root files: Adaptive_Internal_External_Latent_Workspace_Full_Project_Report.md, CODEBASE_MAP.md, Latent_External_Workspace_MVP_Build_Specification_v3.md, Participant_Information_Sheet_LIMINAL.md, Progress.md, README.md, benchmark_evaluation_challenges_and_fixes_report.md, capacity_starvation_results_report.md, current_implementation.md, deepsk.md, evalution_strategy.md, hypothesis.md (+14)
```

## Hub files (most imported — read these to learn the core abstractions)
- src/data/dataset.py — imported by 71 — Vocabulary, ReasoningDataset, collate_reasoning_batch
- src/utils/config.py — imported by 70 — ModelConfig, ActivityConfig, ResolutionConfig, ExternalConfig
- src/data/prontoqa_adapter.py — imported by 63 — ProntoQA & ProsQA → LIMINAL fact-tuple adapter.
- src/models/model.py — imported by 54 — ReasoningModel
- src/utils/checkpoint.py — imported by 27 — save_checkpoint, load_checkpoint, resolve_checkpoint_path
- src/training/losses.py — imported by 18 — LossComputer
- src/data/arithmetic.py — imported by 14 — ArithmeticGenerator
- src/utils/device.py — imported by 14 — get_device, print_hardware_info
- src/models/sequential_model.py — imported by 12 — SequentialReasoningModel
- src/training/trainer.py — imported by 12 — Trainer

## Tests
- 46 test files: .agents/teamwork/ (25), tests/ (21)

## TODO/FIXME/HACK markers
- 18 total; most in: .agents/skills/codebase-map/scripts/map_codebase.py (7), agent-scripts/map_codebase.py (7), CODEBASE_MAP.md (3), .agents/skills/codebase-map/SKILL.md (1)

## Suggested reading order
1. agent-scripts/map_codebase.py
2. scripts/ablate_zero_write.py
3. scripts/analyze_activity.py
4. src/data/dataset.py
5. src/utils/config.py
6. src/data/prontoqa_adapter.py
7. src/models/model.py
8. src/utils/checkpoint.py
9. src/training/losses.py
10. src/data/arithmetic.py
11. src/utils/device.py

## Key files (ordered by importance: entry points, import-hubs, size)
- **src/data/dataset.py** (Python, 168L, ~1.6k tok, imported by 71)
  - `class Vocabulary` — Vocabulary mapping string tokens to integer indices across all fact fields. [__init__, build_from_records, total_vocab_size, encode_fact, decode_fact]
  - `class ReasoningDataset(Dataset)` — PyTorch Dataset for synthetic multi-step reasoning tasks. [__init__]
  - `def collate_reasoning_batch(batch)` — Collate variable-length fact sequences into padded batch tensors.
- **src/utils/config.py** (Python, 210L, ~2.4k tok, imported by 70)
  - `class ModelConfig`
  - `class ActivityConfig`
  - `class ResolutionConfig`
  - `class ExternalConfig`
  - `class PersistenceConfig`
  - `class DataConfig`
  - `class TrainingConfig`
  - `class Config`
  - `def _deep_update(base, overrides)` — Recursively update nested dictionaries.
  - `def load_config(path, overrides)` — Load YAML config file, apply optional dictionary overrides, and return a frozen Config.
  - `def set_seed(seed)` — Set random seed across standard library, NumPy, and PyTorch for deterministic replay.
- **src/data/prontoqa_adapter.py** (Python, 632L, ~6.5k tok, imported by 63) — ProntoQA & ProsQA → LIMINAL fact-tuple adapter.
  - `def _parse_statement(sentence)` — Convert one controlled-English sentence to ≥1 LIMINAL fact dicts.
  - `def _parse_query(query_text)` — Return a single query fact encoding the query subject and property.
  - `class ProntoQAAdapter` — Convert ProntoQA / ProsQA data to LIMINAL's internal fact-tuple format. [load_from_json, load_prosqa_from_json, load_prosqa_curriculum, load_from_huggingface]
  - `def load_prontoqa(data_dir, split, max_hops, use_huggingface)` — Top-level convenience wrapper for ProntoQA.
  - `def load_prosqa(data_dir, split, max_hops)` — Top-level convenience wrapper for ProsQA (Coconut repo format).
- **src/models/model.py** (Python, 293L, ~3.4k tok, imported by 54)
  - imports: src/data/dataset.py, src/models/decoder.py, src/models/encoder.py, src/models/external_workspace.py, src/models/latent_workspace.py, src/utils/config.py
  - `class ReasoningModel(nn.Module)` — End-to-end reasoning model composing Encoder -> LatentWorkspace -> Decoder. [__init__, forward]
- **src/utils/checkpoint.py** (Python, 137L, ~1.2k tok, imported by 27)
  - `def save_checkpoint(model, optimizer, epoch, metrics, path)` — Save model checkpoint. Optionally copy to Google Drive / external storage path.
  - `def load_checkpoint(path, model, optimizer, device, strict)` — Load checkpoint into model and optimizer.
  - `def resolve_checkpoint_path(path, drive_path)` — Resolve a checkpoint path across local directory, Colab paths, and Drive.
- **src/training/losses.py** (Python, 175L, ~2.0k tok, imported by 18)
  - imports: src/utils/config.py
  - `class LossComputer(nn.Module)` — Computes total composite loss with modular loss breakdown. [__init__, forward]
- **src/data/arithmetic.py** (Python, 436L, ~4.8k tok, imported by 14)
  - imports: src/data/ext_sensitive_hard.py, src/data/externalisation_sensitive.py, src/utils/config.py
  - `class ArithmeticGenerator` — Synthetic dataset generator for relational and multi-step arithmetic tasks. [__init__, generate_dataset, generate_sequence_dataset, save_jsonl, load_jsonl]
- **src/utils/device.py** (Python, 24L, ~180 tok, imported by 14)
  - `def get_device()` — Return best available device (cuda if available, otherwise cpu).
  - `def print_hardware_info()` — Print runtime hardware detection — call at start of every run.
- **src/training/trainer.py** (Python, 249L, ~2.4k tok, imported by 12)
  - imports: src/models/externaliser.py, src/training/losses.py, src/training/schedules.py, src/utils/checkpoint.py, src/utils/config.py
  - `class Trainer` — Trainer managing training/eval loops, optimization, checkpointing, and metric logging. [__init__, train, evaluate, resume_from]
- **src/models/sequential_model.py** (Python, 152L, ~1.6k tok, imported by 12)
  - imports: src/data/dataset.py, src/models/external_workspace.py, src/models/model.py, src/models/persistence.py, src/utils/config.py
  - `class SequentialReasoningModel(nn.Module)` — Multi-turn sequential reasoning wrapper supporting persistent latent state [__init__, forward]
- **src/models/external_workspace.py** (Python, 205L, ~2.2k tok, imported by 10) — Phase 5 — External Workspace: structured, inspectable scratchpad.
  - `class ExternalRecordType(IntEnum)`
  - `class ExternalWorkspaceState` — Mutable data container for a batch of external workspace scratchpads. [init_empty, clone, reset_pass_flags, to_dict, to_json, from_dict, from_json, corrupt_swap_value, corrupt_zero_record, corrupt_noise_record]
- **src/data/sequence_dataset.py** (Python, 107L, ~983 tok, imported by 10)
  - imports: src/data/dataset.py
  - `class SequenceReasoningDataset(Dataset)` — PyTorch Dataset for multi-turn sequence reasoning tasks (Phase 4). [__init__]
  - `def collate_sequence_batch(batch)` — Collate variable-turn and variable-fact sequences into padded batch tensors.
- **scripts/run_external_coupling_EX1.py** (Python, 498L, ~5.6k tok, entry point, imported by 2) — EX1: DNC / MANN Two-Phase Bootstrap Training for LIMINAL External Workspace Coupling.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/models/readout.py, src/training/losses.py, src/utils/checkpoint.py (+1)
  - `class WorkspaceCoupledQueryReadout(nn.Module)` — Fuses query-conditioned entity slots with external workspace records. [__init__, forward]
  - `class CoupledReasoningModel(nn.Module)` — Wraps ReasoningModel with WorkspaceCoupledQueryReadout on the prediction path. [__init__, config, workspace, decoder, forward]
  - `def compute_bootstrap_ci(preds, labels, n_bootstraps, seed)`
  - `def evaluate_coupled_model(model, dl, device)`
  - `def run_experiment(seed, parent_dir)`
- **src/models/encoder.py** (Python, 177L, ~1.8k tok, imported by 4)
  - `class Encoder(nn.Module)` — Encodes input facts into an initial latent workspace representation. [__init__, slot_index, forward]
- **scripts/run_external_coupling_EX2.py** (Python, 514L, ~5.7k tok, entry point, imported by 1) — EX2: Recurrent Entity Networks Per-Slot Read Queries for LIMINAL External Coupling.
  - imports: scripts/run_external_coupling_EX1.py, src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/training/losses.py, src/utils/checkpoint.py (+1)
  - `class PerSlotEntityReadController(nn.Module)` — Recurrent Entity Networks (Henaff17) style per-slot cross-attention read controller. [__init__, forward]
  - `class HenaffCoupledReasoningModel(nn.Module)` — Wraps ReasoningModel with PerSlotEntityReadController and WorkspaceCoupledQueryReadout. [__init__, config, workspace, decoder, forward]
  - `def compute_bootstrap_ci(preds, labels, n_bootstraps, seed)`
  - `def evaluate_henaff_model(model, dl, device)`
  - `def run_experiment(seed, parent_dir)`
- **src/models/externaliser.py** (Python, 329L, ~3.7k tok, imported by 3) — Phase 5/7 — Write controllers for the external workspace.
  - imports: src/models/external_workspace.py, src/utils/config.py
  - `class WriteController(nn.Module)` — Deterministic top-K write controller. [__init__, forward]
  - `class LearnedWriteController(nn.Module)` — Differentiable write controller using a Gumbel-softmax write gate. [__init__, set_tau, forward]
- **src/models/readout.py** (Python, 186L, ~1.8k tok, imported by 3)
  - `class InvariantReadout(nn.Module)` — Permutation-invariant aggregation of slot states. [__init__, forward]
  - `class WorkspaceConditionedReadout(nn.Module)` — Approach D: Workspace-Conditioned Readout. [__init__, fuse_proj, forward]
- **.agents/skills/codebase-map/scripts/map_codebase.py** (Python, 805L, ~7.9k tok, entry point) — Build a compact, token-budgeted map of a codebase for an LLM agent.
  - `class FileInfo`
  - `def fmt_tok(n)`
  - `def pl(n, word)`
  - `def est_tokens(lines)`
  - `def list_paths(root)`
  - `def collect(root)`
  - `def first_line(s)`
  - `def parse_python(src)`
  - `def leading_doc(lines, i)`
  - `def regex_symbols(lines, pat, lang)`
  - `def header_comment(lines)`
  - `def go_imports(src)`
  - `def analyze(fi, src)`
  - `def resolve_js(path, spec, pathset)`
  - … +12 more symbols
- **agent-scripts/map_codebase.py** (Python, 804L, ~8.1k tok, entry point) — Build a compact, token-budgeted map of a codebase for an LLM agent.
  - `class FileInfo`
  - `def fmt_tok(n)`
  - `def pl(n, word)`
  - `def est_tokens(lines)`
  - `def list_paths(root)`
  - `def collect(root)`
  - `def first_line(s)`
  - `def parse_python(src)`
  - `def leading_doc(lines, i)`
  - `def regex_symbols(lines, pat, lang)`
  - `def header_comment(lines)`
  - `def go_imports(src)`
  - `def analyze(fi, src)`
  - `def resolve_js(path, spec, pathset)`
  - … +12 more symbols
- **scripts/ablate_zero_write.py** (Python, 271L, ~2.5k tok, entry point) — Zero-Write Ablation & Slot-Corruption Causal Test.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `def _find_controller(model)`
  - `class _ZeroWriteHook` — Replace gate_net with one that always returns -1e9, suppressing all writes. [__init__]
  - `class _CorruptWriteHook` — After each write step zero all written records before returning. [__init__]
  - `def evaluate(model, loader, device, label, num_batches)`
  - `def parse_args()`
  - `def main()`
- **scripts/analyze_demand_sensitivity.py** (Python, 407L, ~3.9k tok, entry point) — Demand-Sensitivity Analysis (LM-Transition Condition 4).
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `def _find_controller(model)`
  - `class _ZeroWriteHook` — Replace gate_net with one that always returns -1e9, suppressing all writes. [__init__]
  - `def run_forward(model, loader, device, num_batches)` — Return per-example predictions and gate fractions across turns.
  - `def analyse(normal_results, zero_results, max_turns)` — Compute per-example write_mattered tag and per-turn group comparisons.
  - `def plot_results(analysis, out_path)`
  - `def parse_args()`
  - `def main()`
- **scripts/analyze_gate_variance.py** (Python, 359L, ~3.6k tok, entry point) — Within-Turn Gate Variance Analysis.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `def spearman_r(x, y)` — Compute Spearman rank correlation coefficient.
  - `def collect_gate_data(model, loader, device, num_batches)` — Return per-turn lists of (gate_fraction, entity_count, ...).
  - `def analyse(data, config)`
  - `def plot_within_turn_variance(results_by_turn, output_dir)`
  - `def parse_args()`
  - `def main()`
- **scripts/analyze_per_turn_ablation.py** (Python, 447L, ~4.5k tok, entry point) — Per-Turn Workspace Ablation (Condition 2 gap).
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `class _WorkspaceResetAtTurnHook` — Zero out the workspace state at the START of a specific turn. [__init__]
  - `def _empty_workspace_like(ws)` — Return a workspace with the same shape/device but all slots empty.
  - `def _run_with_reset(model, facts_seq, fact_mask, turn_mask, reset_at_turn)` — Run the model's sequential forward, clearing workspace before reset_at_turn.
  - `def evaluate_normal(model, loader, device, num_batches)` — Run NORMAL forward, return per-turn accuracy dicts.
  - `def evaluate_with_reset(model, loader, device, reset_at_turn, num_batches)` — Run forward with workspace zeroed at the start of reset_at_turn.
  - `def plot_heatmap(delta_matrix, ablation_turns, eval_turns, out_path)` — Heatmap of delta[ablation_turn, eval_turn]. Negative = workspace was helping.
  - `def parse_args()`
  - `def main()`
- **scripts/analyze_persistence.py** (Python, 291L, ~3.0k tok, entry point) — Phase 4 — Persistence Analysis Script.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `def parse_args()`
  - `def collect_sequential_metrics(model, loader, device)` — Run model on test loader and return per-turn accuracy and gate metrics.
  - `def plot_accuracy_comparison(persistent_accs, reset_accs, output_dir)` — Plot per-turn accuracy comparing persistent vs reset models.
  - `def plot_gate_heatmap(mean_slot_gates, output_dir)` — Plot heatmap of mean persistence gate values per slot across turns.
  - `def main()`
- **scripts/analyze_resolution.py** (Python, 308L, ~3.1k tok, entry point) — Phase 3 — Resolution Analysis Script.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py, src/utils/device.py
  - `def parse_args()`
  - `def collect_test_outputs(model, loader, device)` — Run model on test set and collect per-example diagnostics.
  - `def plot_step_histogram(records, out_dir)` — 1. Distribution of effective step counts across full test set.
  - `def plot_steps_by_family(records, out_dir)` — 2. Step count broken down by task family.
  - `def plot_halt_probability_trajectory(records, out_dir)` — 3. Mean halt probability at each step index.
  - `def plot_steps_vs_accuracy(records, out_dir)` — 4. Bin examples by step count and compute accuracy per bin.
  - `def plot_activity_resolution_heatmap(records, out_dir)` — 5. Activity × Resolution: mean per-slot gate at each reasoning step.
  - `def main()`
- **scripts/analyze_selectivity.py** (Python, 492L, ~5.0k tok, entry point) — Phase 7 — Selectivity Analysis & Verification Runner.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/evaluation/selectivity_analysis.py, src/models/sequential_model.py, src/utils/checkpoint.py (+2)
  - `def parse_args()`
  - `def evaluate_model(model, loader, device, analyser, num_batches)` — Run model on loader, accumulate accuracy and selectivity statistics.
  - `def generate_plots(learned_report, learned_eval, baseline_eval, output_dir)` — Generate and save publication-grade visualization plots.
  - `def main()`
- **scripts/analyze_three_way_demand.py** (Python, 474L, ~4.6k tok, entry point) — Three-Way Demand-Sensitivity Analysis with Bootstrap CIs.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `def _find_controller(model)`
  - `class _ZeroWriteHook` — Replace gate_net with one that always returns -1e9, suppressing all writes. [__init__]
  - `def bootstrap_mean_diff(a, b, n_boot, rng)` — Bootstrap 95% CI for mean(a) - mean(b). Returns (lower, upper, observed_diff).
  - `def run_forward(model, loader, device, num_batches)` — Collect per-example per-turn correctness and gate fractions.
  - `def classify_examples(normal_results, zero_results)` — Assign each example to one of three groups.
  - `def analyse(normal_results, zero_results, groups, max_turns, n_boot)`
  - `def plot_results(analysis, out_path)`
  - `def parse_args()`
  - `def main()`
- **scripts/diagnose_encoding_preservation.py** (Python, 276L, ~2.9k tok, entry point) — Test 2: Encoding Preservation & Information Bottleneck Diagnostics.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/encoder.py
  - `def evaluate_encoding_capacity(records, vocab, ckpt_dir, slot_counts, latent_dim)`
  - `def main()`
- **scripts/diagnose_signal_propagation.py** (Python, 383L, ~4.0k tok, entry point) — Phase 9 — Signal-propagation diagnostic (the test the earlier report was missing).
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def _stage_stats(tensor, name)` — Between- vs within-example dispersion of a per-example representation.
  - `def _effective_rank(tensor)` — Participation ratio of the between-example covariance spectrum.
  - `def oracle_reachability(records)` — Solve ProsQA by BFS over the *same* fact tuples the model receives.
  - `def _build_model(args)` — Resolve (model_cfg, ext_cfg, vocab_or_None, source_label).
  - `def main()`
- **scripts/diagnose_workspace_intervention.py** (Python, 293L, ~3.2k tok, entry point) — Test 1: Workspace Intervention Diagnostics on Condition B / Iteration Models.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/external_workspace.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def evaluate_with_intervention(model, dataloader, intervention_type, device)`
  - `def main()`
- **scripts/diagnose_write_gate.py** (Python, 305L, ~3.1k tok, entry point) — Diagnostic Script for Iteration 3: Anchored Write Gate Evaluation.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def evaluate_write_gates(model, dataloader, device, target_min, target_max)` — Evaluate write gate statistics across the dataloader.
  - `def main()`
- scripts/finalize_e1b.py (Python, ~3.7k tok): compute_bootstrap_ci, evaluate_detailed, main
- scripts/generate_pis_document.py (Python, ~5.1k tok): create_element, make_run, make_para, build_pis_document
- scripts/plot_eval_curves.py (Python, ~2.2k tok): _load_results, plot_accuracy_vs_hop, plot_summary_bars, plot_coconut_comparison, main
- scripts/run_ablations_e2_e5.py (Python, ~4.9k tok): compute_bootstrap_ci, evaluate_model_detailed, run_single_ablation, main
- scripts/run_causal_experiment.py (Python, ~4.6k tok): parse_args, _find_occupied_slots_batch0, _maybe_copy_to_drive, main
- scripts/run_eval_benchmarks.py (Python, ~4.8k tok): ConditionResult, EvalResults, _patch_config, _load_model_for_condition, _evaluate_records, _evaluate_by_hop, _load_dataset, main
- scripts/run_external_coupling_EX3.py (Python, ~6.9k tok): UncertaintyLearnedWriteController, PonderReasoningModel, PonderLossComputer, compute_bootstrap_ci, evaluate_ponder_model, run_experiment
- scripts/run_external_coupling_EX4.py (Python, ~5.2k tok): IntermediateDerivationModel, compute_bootstrap_ci, evaluate_scratchpad_model, run_experiment
- scripts/run_external_coupling_FINAL.py (Python, ~3.0k tok): FinalCoupledModel, compute_bootstrap_ci, evaluate_model, train_seed, main
- scripts/run_phase8a_benchmark.py (Python, ~3.8k tok): _parse_args, _save_json, _save_csv, _save_markdown_table, _save_plots, main
- scripts/run_validation_A.py (Python, ~4.3k tok): FinalCoupledModel, load_model, condition_name, run_all_conditions, compute_condition_metrics, main
- scripts/run_validation_B.py (Python, ~3.4k tok): ControllableCoupledModel, evaluate_condition, train_and_eval_mode, main
- scripts/run_validation_C.py (Python, ~3.8k tok): FinalCoupledModel, load_coupled, main
- scripts/run_validation_D.py (Python, ~3.9k tok): FinalCoupledModel, compute_bootstrap_ci, evaluate_split, train_seed, main
- scripts/run_validation_e10.py (Python, ~3.8k tok): compute_bootstrap_ci, eval_with_intervention, train_condition, main
- scripts/run_validation_e1a.py (Python, ~4.7k tok): compute_bootstrap_ci, evaluate_unfiltered_records, audit_adapter_leakage, main
- scripts/run_validation_e6.py (Python, ~3.6k tok): compute_bootstrap_ci, evaluate_gate_mode, main
- scripts/run_validation_e7.py (Python, ~3.4k tok): compute_bootstrap_ci, evaluate_records, main
- scripts/run_validation_e8.py (Python, ~3.2k tok): compute_bootstrap_ci, eval_model, train_seed, main
- scripts/run_validation_e9.py (Python, ~4.3k tok): compute_bootstrap_ci, evaluate_records_detailed, main
- scripts/train_benchmark.py (Python, ~7.7k tok): _TeeLogger, parse_args, main
- scripts/compare_baselines.py (Python, ~1.7k tok): load_metrics, build_model_for_config, plot_comparison, main
- scripts/analyze_activity.py (Python, ~1.7k tok): parse_args, main
- scripts/train_sequential.py (Python, ~1.5k tok): parse_args, main
- scripts/train.py (Python, ~1.2k tok): parse_args, main
- src/data/clutrr_adapter.py (Python, ~4.1k tok): _parse_story, _encode_query, CLUTRRAdapter, load_clutrr
- src/models/latent_workspace.py (Python, ~6.9k tok): WorkspaceSnapshot, LatentWorkspace
- scripts/diagnose_reasoning_horizon.py (Python, ~1.1k tok): evaluate_horizon, main
- src/evaluation/metrics.py (Python, ~646 tok): compute_accuracy, count_parameters, evaluate_model_detailed
- scripts/evaluate.py (Python, ~469 tok): parse_args, main
- src/models/message_passing.py (Python, ~1.1k tok): MessagePassingLayer
- src/models/persistence.py (Python, ~920 tok): PersistenceGate
- src/data/ext_sensitive_hard.py (Python, ~2.7k tok): ExtSensitiveHardGenerator
- src/data/externalisation_sensitive.py (Python, ~2.3k tok): ExternalisationSensitiveGenerator
- src/evaluation/activity_analysis.py (Python, ~2.6k tok): collect_activity_data, compute_activity_stats, plot_activity_heatmap, plot_per_class_activity, plot_activity_over_steps
- src/evaluation/causal_intervention.py (Python, ~4.2k tok): CorruptionType, InterventionConfig, InterventionResult, _apply_corruption, _compute_trajectory_distance, _compute_answer_kl, _accuracy_from_logits, run_causal_intervention, run_all_corruption_types, print_intervention_summary
- src/evaluation/phase8a_benchmark.py (Python, ~5.7k tok): build_canonical_vocab, _build_model_vocab, build_eval_dataset, _remap_state_dict_to_sequential, load_model, _extract_batch_metrics, evaluate_model, measure_latency, Phase8Evaluator, _log_result
- src/evaluation/selectivity_analysis.py (Python, ~2.0k tok): compute_gate_stats, SelectivityAnalyser, save_selectivity_report
- src/training/sequential_trainer.py (Python, ~3.4k tok): SequentialTrainer
- src/models/resolution.py (Python, ~692 tok): HaltGate
- src/training/schedules.py (Python, ~411 tok): gumbel_tau_for_epoch, write_sparsity_lambda_for_epoch
- src/models/activity.py (Python, ~379 tok): ActivityGate
- src/models/reader.py (Python, ~1.5k tok): ReadController
- src/models/decoder.py (Python, ~206 tok): Decoder
- src/data/obligation_network.py (Python, ~4.5k tok): ObligationNetworkGenerator, make_obligation_network_generator
- src/data/relational_graph.py (Python, ~5.5k tok): _RelationalGraph, RelationalGraphGenerator, make_relational_graph_generator
- src/models/relationships.py (Python, ~577 tok): EdgeAdapter
- .agents/teamwork/teamwork_worker_m4_2/tune_m4.py (Python, ~1.7k tok): load_bidi_curriculum
- .agents/teamwork/teamwork_worker_m4_2/check_preds_distribution.py (Python, ~1.6k tok): build_records
- .agents/teamwork/teamwork_worker_m4_2/compare_edge_directions.py (Python, ~1.6k tok): load_data
- .agents/teamwork/teamwork_worker_m4_2/eval_depth_splits.py (Python, ~1.5k tok): build_records
- .agents/teamwork/teamwork_worker_m4_1/diag_d3.py (Python, ~1.4k tok): eval_and_report
- src/evaluation/workspace_analysis.py (Python, ~1.1k tok): compute_workspace_occupancy, compute_type_distribution, extract_read_write_heatmap, export_workspace_trajectory_json
- scripts/run_automated_pipeline.py (Python, ~1.1k tok): run_step
- scripts/run_pipeline_condition_B.py (Python, ~859 tok): run_step
- .agents/teamwork/teamwork_worker_m4_1/trace_diff.py (Python, ~841 tok): trace_sample
- .agents/teamwork/teamwork_worker_m4_2/compare_e0_details.py (Python, ~695 tok): inspect_e0
- .agents/teamwork/teamwork_worker_m4_2/check_aliasing_rate.py (Python, ~559 tok): check_aliasing
- .agents/teamwork/teamwork_worker_m4_2/analyze_sets.py (Python, ~545 tok): analyze_set
- .agents/teamwork/teamwork_worker_m4_2/eval_ckpt.py (Python, ~457 tok): eval_records
- .agents/teamwork/teamwork_worker_m4_2/eval_train_splits.py (Python, ~420 tok): eval_split
- .agents/teamwork/teamwork_worker_m4_2/compare_edges_exact_more.py (Python, ~404 tok): inspect_graph
- .agents/teamwork/teamwork_worker_m4_2/check_target_symbols.py (Python, ~401 tok): get_targets
- .agents/teamwork/teamwork_worker_m4_2/compare_graph_context.py (Python, ~388 tok): inspect_ex
- .agents/teamwork/teamwork_worker_m4_2/check_fell_through.py (Python, ~234 tok): check_fell_through
- src/models/__init__.py (Python, ~201 tok): 
- src/utils/__init__.py (Python, ~102 tok): 
- src/evaluation/__init__.py (Python, ~65 tok): 
- src/training/__init__.py (Python, ~49 tok): 
- src/__init__.py (Python, ~21 tok): 
- src/data/__init__.py (Python, ~15 tok): 

## Other files
- DATA/generated_ood_data/: 1hop_AndElim_2testhops_random_noadj.json, 1hop_AndElim_3testhops_random_noadj.json, 1hop_AndElim_random_noadj.json, 1hop_AndIntro_2testhops_random_noadj.json, 1hop_AndIntro_3testhops_random_noadj.json, 1hop_AndIntro_random_noadj.json, 1hop_OOD_OrElim_3proofwidth_random_noadj.json, 1hop_OOD_ProofByContra_random_noadj.json, +71 more
- .agents/teamwork/teamwork_worker_m4_1/: BRIEFING.md, DISPATCH.md, check_labels.py, check_native.py, compare_exact3.py, debug_exact3.py, debug_mispredictions.py, debug_steps.py, +28 more
- .agents/teamwork/teamwork_worker_m4_2/: BRIEFING.md, DISPATCH.md, check_collisions.py, check_graph_paths.py, check_labels_split.py, check_orig_labels.py, check_tr_exact_cm.py, check_v0_gt1.py, +19 more
- (root)/: Adaptive_Internal_External_Latent_Workspace_Full_Project_Report.md, CODEBASE_MAP.md, Latent_External_Workspace_MVP_Build_Specification_v3.md, Participant_Information_Sheet_LIMINAL.md, Progress.md, README.md, benchmark_evaluation_challenges_and_fixes_report.md, capacity_starvation_results_report.md, +18 more
- tests/: __init__.py, test_activity.py, test_adversarial_m1.py, test_adversarial_m2.py, test_adversarial_m3.py, test_adversarial_m4.py, test_approach_c_loss.py, test_causal_intervention.py, +13 more
- configs/experiments/: capacity_starvation.yaml, capacity_starvation_seed43.yaml, causal_intervention.yaml, disentangled_n3_seed42.yaml, disentangled_n3_seed43.yaml, external_ablation.yaml, externalisation_comparison.yaml, fair_hard_n3.yaml, +10 more
- results/diagnostics/: V6_signal.json, condA_N8_entity.json, condA_N8_key.json, condA_N8_positional.json, condA_final_check.json, fit_G2_signal.json, fresh_N32_entity.json, fresh_N32_entity_rel.json, +7 more
- results/iteration_4/: config.yaml, diagnostic_after.json, diagnostic_before.json, encoding_preservation.json, encoding_preservation_reviewer.json, eval_benchmarks.json, iteration_report.md, metrics.json, +3 more
- .agents/teamwork/victory_auditor/: BRIEFING.md, DISPATCH.md, audit_checkpoints.py, check_patterns.py, evaluate_m4_causal.py, handoff.md, independent_benchmark_eval.py, progress.md, +1 more
- results/validation/E1b_retrain_unfiltered/: config.yaml, diagnostic_after.json, diagnostic_before.json, diagnostics.json, eval_benchmarks.json, experiment_spec.json, iteration_report.md, metrics.json
- .agents/teamwork/orchestrator_m4_resumed/: BRIEFING.md, DISPATCH.md, EXPLORER_SYNTHESIS.md, GATE_STATUS.md, PROJECT.md, handoff.md, progress.md
- configs/: activity_graph.yaml, base.yaml, persistence_graph.yaml, persistence_incremental.yaml, persistence_incremental_reset.yaml, persistence_reset.yaml, resolution_graph.yaml
- .agents/teamwork/m2_auditor/: BRIEFING.md, DISPATCH.md, diagnostic_check_iteration_1.json, diagnostic_check_iteration_2.json, handoff.md, progress.md
- .agents/teamwork/m3_auditor/: BRIEFING.md, DISPATCH.md, diagnostic_check_iteration_3.json, handoff.md, inspect_checkpoint.py, progress.md
- .agents/teamwork/orchestrator/: BRIEFING.md, DISPATCH.md, GATE_STATUS.md, PROJECT.md, handoff.md, progress.md
- .agents/teamwork/orchestrator_m4/: BRIEFING.md, DISPATCH.md, EXPLORER_SYNTHESIS.md, GATE_STATUS.md, PROJECT.md, progress.md
- .agents/teamwork/m1_auditor/: BRIEFING.md, DISPATCH.md, handoff.md, progress.md, reproduced_diagnostic.json
- results/iteration_1/: config.yaml, diagnostic_after.json, diagnostic_before.json, iteration_report.md, metrics.json
- results/iteration_2/: config.yaml, diagnostic_after.json, diagnostic_before.json, iteration_report.md, metrics.json
- results/iteration_3/: config.yaml, diagnostic_after.json, diagnostic_before.json, iteration_report.md, metrics.json
- results/validation/E2_dag_only/: config.yaml, diagnostics.json, experiment_spec.json, iteration_report.md, metrics.json
- results/validation/E3_curriculum_only/: config.yaml, diagnostics.json, experiment_spec.json, iteration_report.md, metrics.json
- results/validation/E4_bidir_only/: config.yaml, diagnostics.json, experiment_spec.json, iteration_report.md, metrics.json
- results/validation/E5_query_readout_only/: config.yaml, diagnostics.json, experiment_spec.json, iteration_report.md, metrics.json
- .agents/teamwork/m1_challenger_1/: BRIEFING.md, DISPATCH.md, handoff.md, progress.md
- … +151 more directories

_Skipped: 95 other file types; 58 lock/minified/binary; 3 too large to parse (listed only)_
