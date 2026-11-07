# Codebase map: LIMINAL
_324 files · ~20837.0k tokens of source in scope · this map ≈ 8.3k tokens (0% of reading everything)_

## How to use this map
- Use it for orientation, then open only the files the task needs. Grep for specifics instead of reading whole directories.
- Symbols and import edges are heuristic (regex/AST, static imports only). Verify by reading a file before making claims about it.
- Zoom in with `--focus <subdir>`; raise detail with `--budget N`.

## Purpose (from README)
> *"Don't just use latent space to represent the answer. Make the latent space itself the place where the computation happens."*

## Languages
- JSON: 172 files, ~20514.3k tok (98%)
- Python: 81 files, ~204.9k tok (0%)
- Markdown: 25 files, ~101.9k tok (0%)
- YAML: 45 files, ~15.7k tok (0%)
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
results/ — 104 files, ~299.1k tok, mostly JSON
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
  fair_hard_n8_lam002/ — 1 file, ~16.1k tok, mostly JSON
  hard_task_n8_seed42/ — 1 file, ~15.2k tok, mostly JSON
  … +25 more dirs
src/ — 42 files, ~82.8k tok, mostly Python
  data/ — 10 files, ~31.1k tok, mostly Python
  models/ — 15 files, ~24.3k tok, mostly Python
  evaluation/ — 7 files, ~16.5k tok, mostly Python
  training/ — 5 files, ~7.1k tok, mostly Python
  utils/ — 4 files, ~3.8k tok, mostly Python
scripts/ — 25 files, ~70.9k tok, mostly Python
tests/ — 12 files, ~35.2k tok, mostly Python
configs/ — 27 files, ~11.4k tok, mostly YAML
  experiments/ — 18 files, ~9.4k tok, mostly YAML
  baselines/ — 2 files, ~178 tok, mostly YAML
.agents/ — 2 files, ~9.1k tok, mostly Markdown
  skills/ — 2 files, ~9.1k tok, mostly Markdown
agent-scripts/ — 1 file, ~8.1k tok, mostly Python
LIMINAL_results/ — 2 files, ~261 tok, mostly JSON
  phase_7_selectivity/ — 1 file, ~155 tok, mostly JSON
  phase_4_persistence/ — 1 file, ~106 tok, mostly JSON
notebooks/ — 2 files, ~260 tok, mostly JSON
root files: Adaptive_Internal_External_Latent_Workspace_Full_Project_Report.md, CODEBASE_MAP.md, Latent_External_Workspace_MVP_Build_Specification_v3.md, Participant_Information_Sheet_LIMINAL.md, README.md, benchmark_evaluation_challenges_and_fixes_report.md, capacity_starvation_results_report.md, current_implementation.md, deepsk.md, evalution_strategy.md, hypothesis.md, implementation_plan.md (+13)
```

## Hub files (most imported — read these to learn the core abstractions)
- src/utils/config.py — imported by 31 — ModelConfig, ActivityConfig, ResolutionConfig, ExternalConfig
- src/data/dataset.py — imported by 23 — Vocabulary, ReasoningDataset, collate_reasoning_batch
- src/utils/checkpoint.py — imported by 18 — save_checkpoint, load_checkpoint, resolve_checkpoint_path
- src/data/arithmetic.py — imported by 14 — ArithmeticGenerator
- src/utils/device.py — imported by 14 — get_device, print_hardware_info
- src/models/sequential_model.py — imported by 12 — SequentialReasoningModel
- src/data/sequence_dataset.py — imported by 10 — SequenceReasoningDataset, collate_sequence_batch
- src/models/model.py — imported by 10 — ReasoningModel
- src/models/external_workspace.py — imported by 7 — Phase 5 — External Workspace: structured, inspectable scratchpad.
- src/data/prontoqa_adapter.py — imported by 6 — ProntoQA & ProsQA → LIMINAL fact-tuple adapter.

## Tests
- 12 test files: tests/ (12)

## TODO/FIXME/HACK markers
- 18 total; most in: .agents/skills/codebase-map/scripts/map_codebase.py (7), agent-scripts/map_codebase.py (7), CODEBASE_MAP.md (3), .agents/skills/codebase-map/SKILL.md (1)

## Suggested reading order
1. agent-scripts/map_codebase.py
2. scripts/ablate_zero_write.py
3. scripts/analyze_activity.py
4. src/utils/config.py
5. src/data/dataset.py
6. src/utils/checkpoint.py
7. src/data/arithmetic.py
8. src/utils/device.py
9. src/models/sequential_model.py
10. src/models/model.py
11. src/data/sequence_dataset.py

## Key files (ordered by importance: entry points, import-hubs, size)
- **src/utils/config.py** (Python, 205L, ~2.3k tok, imported by 31)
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
- **src/data/dataset.py** (Python, 168L, ~1.6k tok, imported by 23)
  - `class Vocabulary` — Vocabulary mapping string tokens to integer indices across all fact fields. [__init__, build_from_records, total_vocab_size, encode_fact, decode_fact]
  - `class ReasoningDataset(Dataset)` — PyTorch Dataset for synthetic multi-step reasoning tasks. [__init__]
  - `def collate_reasoning_batch(batch)` — Collate variable-length fact sequences into padded batch tensors.
- **src/utils/checkpoint.py** (Python, 137L, ~1.2k tok, imported by 18)
  - `def save_checkpoint(model, optimizer, epoch, metrics, path)` — Save model checkpoint. Optionally copy to Google Drive / external storage path.
  - `def load_checkpoint(path, model, optimizer, device, strict)` — Load checkpoint into model and optimizer.
  - `def resolve_checkpoint_path(path, drive_path)` — Resolve a checkpoint path across local directory, Colab paths, and Drive.
- **src/data/arithmetic.py** (Python, 436L, ~4.8k tok, imported by 14)
  - imports: src/data/ext_sensitive_hard.py, src/data/externalisation_sensitive.py, src/utils/config.py
  - `class ArithmeticGenerator` — Synthetic dataset generator for relational and multi-step arithmetic tasks. [__init__, generate_dataset, generate_sequence_dataset, save_jsonl, load_jsonl]
- **src/utils/device.py** (Python, 24L, ~180 tok, imported by 14)
  - `def get_device()` — Return best available device (cuda if available, otherwise cpu).
  - `def print_hardware_info()` — Print runtime hardware detection — call at start of every run.
- **src/models/sequential_model.py** (Python, 152L, ~1.6k tok, imported by 12)
  - imports: src/data/dataset.py, src/models/external_workspace.py, src/models/model.py, src/models/persistence.py, src/utils/config.py
  - `class SequentialReasoningModel(nn.Module)` — Multi-turn sequential reasoning wrapper supporting persistent latent state [__init__, forward]
- **src/models/model.py** (Python, 267L, ~3.0k tok, imported by 10)
  - imports: src/data/dataset.py, src/models/decoder.py, src/models/encoder.py, src/models/latent_workspace.py, src/utils/config.py
  - `class ReasoningModel(nn.Module)` — End-to-end reasoning model composing Encoder -> LatentWorkspace -> Decoder. [__init__, forward]
- **src/data/sequence_dataset.py** (Python, 107L, ~983 tok, imported by 10)
  - imports: src/data/dataset.py
  - `class SequenceReasoningDataset(Dataset)` — PyTorch Dataset for multi-turn sequence reasoning tasks (Phase 4). [__init__]
  - `def collate_sequence_batch(batch)` — Collate variable-turn and variable-fact sequences into padded batch tensors.
- **src/models/external_workspace.py** (Python, 205L, ~2.2k tok, imported by 7) — Phase 5 — External Workspace: structured, inspectable scratchpad.
  - `class ExternalRecordType(IntEnum)`
  - `class ExternalWorkspaceState` — Mutable data container for a batch of external workspace scratchpads. [init_empty, clone, reset_pass_flags, to_dict, to_json, from_dict, from_json, corrupt_swap_value, corrupt_zero_record, corrupt_noise_record]
- **src/data/prontoqa_adapter.py** (Python, 451L, ~4.5k tok, imported by 6) — ProntoQA & ProsQA → LIMINAL fact-tuple adapter.
  - `def _parse_statement(sentence)` — Convert one controlled-English sentence to ≥1 LIMINAL fact dicts.
  - `def _parse_query(query_text)` — Return a single query fact encoding the query subject and property.
  - `class ProntoQAAdapter` — Convert ProntoQA / ProsQA data to LIMINAL's internal fact-tuple format. [load_from_json, load_prosqa_from_json, load_from_huggingface]
  - `def load_prontoqa(data_dir, split, max_hops, use_huggingface)` — Top-level convenience wrapper for ProntoQA.
  - `def load_prosqa(data_dir, split, max_hops)` — Top-level convenience wrapper for ProsQA (Coconut repo format).
- **src/training/losses.py** (Python, 96L, ~1.1k tok, imported by 5)
  - imports: src/utils/config.py
  - `class LossComputer` — Computes total composite loss with modular loss breakdown. [__init__]
- **src/models/externaliser.py** (Python, 329L, ~3.7k tok, imported by 3) — Phase 5/7 — Write controllers for the external workspace.
  - imports: src/models/external_workspace.py, src/utils/config.py
  - `class WriteController(nn.Module)` — Deterministic top-K write controller. [__init__, forward]
  - `class LearnedWriteController(nn.Module)` — Differentiable write controller using a Gumbel-softmax write gate. [__init__, set_tau, forward]
- **src/training/trainer.py** (Python, 241L, ~2.3k tok, imported by 3)
  - imports: src/models/externaliser.py, src/training/losses.py, src/training/schedules.py, src/utils/checkpoint.py, src/utils/config.py
  - `class Trainer` — Trainer managing training/eval loops, optimization, checkpointing, and metric logging. [__init__, train, evaluate, resume_from]
- **src/models/encoder.py** (Python, 169L, ~1.7k tok, imported by 3)
  - `class Encoder(nn.Module)` — Encodes input facts into an initial latent workspace representation. [__init__, slot_index, forward]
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
- **scripts/diagnose_encoding_preservation.py** (Python, 178L, ~2.0k tok, entry point) — Test 2: Encoding Preservation & Information Bottleneck Diagnostics.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/encoder.py, src/utils/checkpoint.py, src/utils/config.py
  - `def evaluate_encoding_capacity(records, vocab, slot_counts, latent_dim, device)`
  - `def main()`
- **scripts/diagnose_signal_propagation.py** (Python, 383L, ~4.0k tok, entry point) — Phase 9 — Signal-propagation diagnostic (the test the earlier report was missing).
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def _stage_stats(tensor, name)` — Between- vs within-example dispersion of a per-example representation.
  - `def _effective_rank(tensor)` — Participation ratio of the between-example covariance spectrum.
  - `def oracle_reachability(records)` — Solve ProsQA by BFS over the *same* fact tuples the model receives.
  - `def _build_model(args)` — Resolve (model_cfg, ext_cfg, vocab_or_None, source_label).
  - `def main()`
- **scripts/diagnose_workspace_intervention.py** (Python, 212L, ~2.2k tok, entry point) — Test 1: Workspace Intervention Diagnostics on Condition B.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/external_workspace.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def evaluate_with_intervention(model, dataloader, intervention_type, device)`
  - `def main()`
- **scripts/generate_pis_document.py** (Python, 282L, ~5.1k tok, entry point) — Generates the Sheffield Hallam University Participant Information Sheet (PIS)
  - `def create_element(name)`
  - `def make_run(text, bold, italic)`
  - `def make_para(runs, style, space_before, space_after, bullet)`
  - `def build_pis_document()`
- **scripts/plot_eval_curves.py** (Python, 242L, ~2.2k tok, entry point) — Plot the four diagnostic curves from run_eval_benchmarks.py output.
  - `def _load_results(path)`
  - `def plot_accuracy_vs_hop(results_list, out_dir)` — Curve 1 & 3: accuracy vs. hop depth, one line per condition.
  - `def plot_summary_bars(results_list, out_dir)` — Curve 2: per-condition mean accuracy bar chart.
  - `def plot_coconut_comparison(results_list, out_dir)` — Curve 4: LIMINAL vs. Coconut reference lines on ProntoQA / ProsQA.
  - `def main()`
- **scripts/run_causal_experiment.py** (Python, 476L, ~4.6k tok, entry point) — Phase 6 — Causal Intervention Experiment Runner.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/evaluation/causal_intervention.py, src/models/sequential_model.py, src/utils/checkpoint.py (+2)
  - `def parse_args()`
  - `def _find_occupied_slots_batch0(W_at_step, step)` — Return indices of occupied external workspace slots at a given step (batch item 0).
  - `def _maybe_copy_to_drive(src, drive_path)`
  - `def main()`
- **scripts/run_eval_benchmarks.py** (Python, 522L, ~4.8k tok, entry point) — Evaluation runner for the new benchmark suite.
  - imports: src/data/clutrr_adapter.py, src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/sequential_model.py, src/utils/checkpoint.py, src/utils/config.py (+1)
  - `class ConditionResult`
  - `class EvalResults` [as_curve]
  - `def _patch_config(base_config, condition_key)` — Return a new Config with external settings overridden for this condition.
  - `def _load_model_for_condition(checkpoint_dir, config, vocab, condition_key, device)` — Load checkpoint weights into a model configured for condition_key.
  - `def _evaluate_records(records, model, vocab, batch_size, device)` — Run inference on records; return (n_correct, n_total).
  - `def _evaluate_by_hop(all_records, model, vocab, config, condition_key)` — Evaluate accuracy broken down by hop/proof depth.
  - `def _load_dataset(dataset_name, split, data_dir, min_hops, max_hops)`
  - `def main()`
- **scripts/run_phase8a_benchmark.py** (Python, 449L, ~3.8k tok, entry point) — Phase 8A Benchmark Runner — CLI entry point.
  - imports: src/evaluation/phase8a_benchmark.py
  - `def _parse_args()`
  - `def _save_json(results, out_dir)` — Serialise full results to JSON (numpy scalars → native Python).
  - `def _save_csv(results, out_dir)` — Export a flat CSV with one row per model.
  - `def _save_markdown_table(results, out_dir)` — Write a Markdown comparison table suitable for the Phase 8 report.
  - `def _save_plots(results, out_dir)` — Generate and save publication-quality comparison plots.
  - `def main()`
- **scripts/train_benchmark.py** (Python, 232L, ~2.4k tok, entry point) — Train LIMINAL models on benchmark datasets (ProsQA, CLUTRR).
  - imports: src/data/clutrr_adapter.py, src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/training/losses.py, src/training/trainer.py (+2)
  - `def parse_args()`
  - `def main()`
- **scripts/compare_baselines.py** (Python, 185L, ~1.7k tok, entry point) — Phase 1E: Baseline comparison analysis script.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/evaluation/metrics.py, src/models/model.py, src/utils/config.py
  - `def load_metrics(run_dir)` — Load metrics CSV, deduplicate in case of double-writes.
  - `def build_model_for_config(config_path)` — Instantiate a fresh model from config to count params.
  - `def plot_comparison(metrics_dict, output_dir)` — Generate side-by-side comparison plots.
  - `def main()`
- **scripts/analyze_activity.py** (Python, 187L, ~1.7k tok, entry point) — Phase 2B: Activity Gate Analysis Script.
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/evaluation/activity_analysis.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def parse_args()`
  - `def main()`
- **scripts/train_sequential.py** (Python, 147L, ~1.5k tok, entry point)
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/data/sequence_dataset.py, src/models/sequential_model.py, src/training/sequential_trainer.py, src/utils/config.py (+1)
  - `def parse_args()`
  - `def main()`
- **scripts/train.py** (Python, 132L, ~1.2k tok, entry point)
  - imports: src/data/arithmetic.py, src/data/dataset.py, src/models/model.py, src/training/losses.py, src/training/trainer.py, src/utils/config.py (+1)
  - `def parse_args()`
  - `def main()`
- **src/data/clutrr_adapter.py** (Python, 411L, ~4.1k tok, imported by 2) — CLUTRR → LIMINAL fact-tuple adapter.
  - `def _parse_story(story)` — Parse a CLUTRR story string into LIMINAL fact dicts.
  - `def _encode_query(query, entity1, entity2)` — Encode the query target pair as a single LIMINAL fact.
  - `class CLUTRRAdapter` — Convert CLUTRR data to LIMINAL's internal fact-tuple format. [load_from_huggingface, load_from_csv]
  - `def load_clutrr(data_dir, split, min_hops, max_hops, include_distractors)` — Top-level convenience loader for CLUTRR.
- **src/models/latent_workspace.py** (Python, 588L, ~6.3k tok, imported by 2)
  - imports: src/models/activity.py, src/models/external_workspace.py, src/models/externaliser.py, src/models/message_passing.py, src/models/reader.py, src/models/readout.py (+3)
  - `class WorkspaceSnapshot` — Lightweight container holding a detached mid-trajectory state capture. [__init__]
  - `class LatentWorkspace(nn.Module)` — Unified Latent Workspace supporting Vector, Graph, and Adaptive Resolution modes. [__init__, snapshot, restore, clear_snapshot, forward]
- **scripts/diagnose_reasoning_horizon.py** (Python, 120L, ~1.1k tok, entry point) — Test 3: Reasoning Horizon Diagnostics.
  - imports: src/data/dataset.py, src/data/prontoqa_adapter.py, src/models/model.py, src/utils/checkpoint.py, src/utils/config.py
  - `def evaluate_horizon(model, dataloader, steps, device)`
  - `def main()`
- **src/evaluation/metrics.py** (Python, 77L, ~646 tok, imported by 3)
  - `def compute_accuracy(logits, labels)` — Compute top-1 classification accuracy.
  - `def count_parameters(model)` — Count total and trainable parameters in a PyTorch model.
  - `def evaluate_model_detailed(model, loader, device)` — Run comprehensive evaluation returning per-family and overall accuracy and loss.
- **scripts/evaluate.py** (Python, 57L, ~469 tok, entry point)
  - `def parse_args()`
  - `def main()`
- **src/models/message_passing.py** (Python, 113L, ~1.1k tok, imported by 2)
  - `class MessagePassingLayer(nn.Module)` — Equivariant relational message-passing layer for small slot graphs (N <= 32). [__init__, forward]
- **src/models/persistence.py** (Python, 97L, ~920 tok, imported by 2) — Phase 4 — Persistence: Carry latent state across related sequence turns.
  - `class PersistenceGate(nn.Module)` — Per-slot gating module for blending prior latent state with fresh encoding. [__init__, compute_gate, forward]
- **src/data/ext_sensitive_hard.py** (Python, 289L, ~2.7k tok, imported by 1) — Stage 2 Capacity-Starvation Task — ``ext_sensitive_hard``.
  - `class ExtSensitiveHardGenerator` — Generate 7-turn high-entity-load sequences for capacity-starvation tests. [__init__, generate_dataset]
- src/data/externalisation_sensitive.py (Python, ~2.3k tok): ExternalisationSensitiveGenerator
- src/evaluation/activity_analysis.py (Python, ~2.6k tok): collect_activity_data, compute_activity_stats, plot_activity_heatmap, plot_per_class_activity, plot_activity_over_steps
- src/evaluation/causal_intervention.py (Python, ~4.2k tok): CorruptionType, InterventionConfig, InterventionResult, _apply_corruption, _compute_trajectory_distance, _compute_answer_kl, _accuracy_from_logits, run_causal_intervention, run_all_corruption_types, print_intervention_summary
- src/evaluation/phase8a_benchmark.py (Python, ~5.7k tok): build_canonical_vocab, _build_model_vocab, build_eval_dataset, _remap_state_dict_to_sequential, load_model, _extract_batch_metrics, evaluate_model, measure_latency, Phase8Evaluator, _log_result
- src/evaluation/selectivity_analysis.py (Python, ~2.0k tok): compute_gate_stats, SelectivityAnalyser, save_selectivity_report
- src/training/sequential_trainer.py (Python, ~3.3k tok): SequentialTrainer
- src/models/resolution.py (Python, ~692 tok): HaltGate
- src/training/schedules.py (Python, ~411 tok): gumbel_tau_for_epoch, write_sparsity_lambda_for_epoch
- src/models/activity.py (Python, ~379 tok): ActivityGate
- src/models/reader.py (Python, ~1.5k tok): ReadController
- src/models/readout.py (Python, ~263 tok): InvariantReadout
- src/models/decoder.py (Python, ~206 tok): Decoder
- src/data/obligation_network.py (Python, ~4.5k tok): ObligationNetworkGenerator, make_obligation_network_generator
- src/data/relational_graph.py (Python, ~5.5k tok): _RelationalGraph, RelationalGraphGenerator, make_relational_graph_generator
- src/models/relationships.py (Python, ~577 tok): EdgeAdapter
- src/evaluation/workspace_analysis.py (Python, ~1.1k tok): compute_workspace_occupancy, compute_type_distribution, extract_read_write_heatmap, export_workspace_trajectory_json
- scripts/run_automated_pipeline.py (Python, ~1.1k tok): run_step
- scripts/run_pipeline_condition_B.py (Python, ~859 tok): run_step
- src/models/__init__.py (Python, ~201 tok): 
- src/utils/__init__.py (Python, ~102 tok): 
- src/evaluation/__init__.py (Python, ~65 tok): 
- src/training/__init__.py (Python, ~49 tok): 
- src/__init__.py (Python, ~21 tok): 
- src/data/__init__.py (Python, ~15 tok): 

## Other files
- DATA/generated_ood_data/: 1hop_AndElim_2testhops_random_noadj.json, 1hop_AndElim_3testhops_random_noadj.json, 1hop_AndElim_random_noadj.json, 1hop_AndIntro_2testhops_random_noadj.json, 1hop_AndIntro_3testhops_random_noadj.json, 1hop_AndIntro_random_noadj.json, 1hop_OOD_OrElim_3proofwidth_random_noadj.json, 1hop_OOD_ProofByContra_random_noadj.json, +71 more
- (root)/: Adaptive_Internal_External_Latent_Workspace_Full_Project_Report.md, CODEBASE_MAP.md, Latent_External_Workspace_MVP_Build_Specification_v3.md, Participant_Information_Sheet_LIMINAL.md, README.md, benchmark_evaluation_challenges_and_fixes_report.md, capacity_starvation_results_report.md, current_implementation.md, +17 more
- configs/experiments/: capacity_starvation.yaml, capacity_starvation_seed43.yaml, causal_intervention.yaml, disentangled_n3_seed42.yaml, disentangled_n3_seed43.yaml, external_ablation.yaml, externalisation_comparison.yaml, fair_hard_n3.yaml, +10 more
- results/diagnostics/: V6_signal.json, condA_N8_entity.json, condA_N8_key.json, condA_N8_positional.json, condA_final_check.json, fit_G2_signal.json, fresh_N32_entity.json, fresh_N32_entity_rel.json, +7 more
- tests/: __init__.py, test_activity.py, test_causal_intervention.py, test_data.py, test_encoder_routing.py, test_external_workspace.py, test_learned_externalisation.py, test_persistence.py, +4 more
- configs/: activity_graph.yaml, base.yaml, persistence_graph.yaml, persistence_incremental.yaml, persistence_incremental_reset.yaml, persistence_reset.yaml, resolution_graph.yaml
- DATA/PROSQA/: prosqa_test.json, prosqa_train.json, prosqa_valid.json
- configs/baselines/: static_graph.yaml, vector_baseline.yaml
- notebooks/: persistence_summary.json, selectivity_report.json
- results/activity_graph/: activity_stats.json, metrics.json
- results/demand_sensitivity/fair_hard_n3_lam001/: demand_sensitivity.json, write_mattered_tags.json
- results/demand_sensitivity/fair_hard_n8_lam001/: demand_sensitivity.json, write_mattered_tags.json
- results/phase8a/: phase8a_comparison_table.md, phase8a_metrics.json
- results/progression/fit_A2_pos_N8_d32/: config.yaml, metrics.json
- results/progression/fit_A_pos_N8_d32/: config.yaml, metrics.json
- results/progression/fit_F_entity_N32_d64_rel/: config.yaml, metrics.json
- results/progression/fit_G2_entity_N32_d64_rel_flat/: config.yaml, metrics.json
- results/progression/fit_G_entity_N32_d64_rel_flat/: config.yaml, metrics.json
- results/progression/fit_H_T0/: config.yaml, metrics.json
- results/progression/fit_V1_structure_only_N8_d32/: config.yaml, metrics.json
- results/progression/fit_V2_no_flatten/: config.yaml, metrics.json
- results/progression/fit_V4_edge_gating/: config.yaml, metrics.json
- results/progression/fit_V4b_gate_mask/: config.yaml, metrics.json
- results/progression/fit_V5_query_readout/: config.yaml, metrics.json
- results/progression/fit_V6_query_plus_gate/: config.yaml, metrics.json
- … +54 more directories

_Skipped: 50 other file types; 58 lock/minified/binary; 3 too large to parse (listed only)_
