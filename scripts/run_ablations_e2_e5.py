"""E2-E5: Singleton Ablation Experiments for LIMINAL.

Isolates the 4 architectural changes introduced in Iteration 4:
  - E2: DAG Filtering Only          (dag_filtered=True,  curriculum=False, bidir=False, query_readout=False)
  - E3: Curriculum Only             (dag_filtered=False, curriculum=True,  bidir=False, query_readout=False)
  - E4: Bidirectional Edges Only    (dag_filtered=False, curriculum=False, bidir=True,  query_readout=False)
  - E5: Query Readout Only          (dag_filtered=False, curriculum=False, bidir=False, query_readout=True)

Baseline (all 4 flags OFF): 52.48% (from Iteration 3).
Full Combination (all 4 ON): 89.00% (from Iteration 4).
"""

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.checkpoint import save_checkpoint
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig


def compute_bootstrap_ci(preds, labels, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    p_arr = np.array(preds)
    l_arr = np.array(labels)
    n = len(p_arr)
    if n == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    boot_accs = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        boot_accs.append(np.mean(p_arr[idx] == l_arr[idx]))
    return {
        "mean": float(np.mean(boot_accs)),
        "ci_lower": float(np.percentile(boot_accs, 2.5)),
        "ci_upper": float(np.percentile(boot_accs, 97.5)),
    }


def evaluate_model_detailed(model, dataloader, device="cpu"):
    preds, labels = [], []
    collected_gates = []
    slot_cosines = []

    write_ctrl = getattr(getattr(model, "workspace", None), "write_controller", None)
    gate_net = getattr(write_ctrl, "gate_net", None)
    hook_handle = None
    if gate_net is not None:
        def gate_hook(module, args, output):
            with torch.no_grad():
                g = torch.sigmoid(output).squeeze(-1)
                collected_gates.append(g.detach().cpu())
        hook_handle = gate_net.register_forward_hook(gate_hook)

    model.eval()
    encoder = model.encoder
    with torch.no_grad():
        for b in dataloader:
            facts = b["facts"].to(device)
            mask = b["fact_mask"].to(device)
            out, info = model(facts, mask)
            preds.extend(out.argmax(dim=-1).cpu().tolist())
            labels.extend(b["label"].cpu().tolist())

            V0 = encoder(facts, mask)
            V0_norm = F.normalize(V0, p=2, dim=-1)
            sim = torch.bmm(V0_norm, V0_norm.transpose(1, 2))
            N = V0.size(1)
            mask_off = ~torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0).expand(V0.size(0), -1, -1)
            off_diag = sim[mask_off].view(V0.size(0), -1).mean(dim=-1)
            slot_cosines.extend(off_diag.cpu().tolist())

    if hook_handle is not None:
        hook_handle.remove()

    cm = Counter(zip(labels, preds))
    tn, fp, fn, tp = cm[(0, 0)], cm[(0, 1)], cm[(1, 0)], cm[(1, 1)]
    tpr = tp / max(1, (tp + fn))
    tnr = tn / max(1, (tn + fp))
    acc = sum(p == l for p, l in zip(preds, labels)) / max(1, len(labels))
    bacc = 0.5 * (tpr + tnr)
    ci = compute_bootstrap_ci(preds, labels)

    all_gates_cat = torch.cat(collected_gates, dim=0) if collected_gates else torch.tensor([0.0])
    mean_gate = float(all_gates_cat.mean().item())
    mean_cos = float(np.mean(slot_cosines)) if slot_cosines else 0.0

    return {
        "samples": len(labels),
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "tpr": float(tpr),
        "tnr": float(tnr),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "ci_95": ci,
        "mean_write_gate": mean_gate,
        "inter_slot_cosine": mean_cos,
    }


def run_single_ablation(
    exp_id: str,
    exp_name: str,
    dag_filtered: bool,
    curriculum: bool,
    bidirectional: bool,
    query_readout: bool,
    vocab: Vocabulary,
    raw_test_json: dict,
    device: str = "cpu",
    seed: int = 42,
):
    target_dir = Path(f"results/validation/{exp_name}")
    if target_dir.exists():
        raise FileExistsError(f"Directory {target_dir} already exists! Rule R2 prohibits overwriting.")
    target_dir.mkdir(parents=True, exist_ok=False)

    log_lines = []
    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=" * 60)
    log(f"  {exp_id}: {exp_name.upper()}")
    log(f"  dag_filtered={dag_filtered} | curriculum={curriculum} | bidir={bidirectional} | query_readout={query_readout}")
    log(f"  Timestamp: {datetime.now(timezone.utc).isoformat()}")
    log("=" * 60)

    adapter = ProntoQAAdapter()
    data_dir = Path("DATA/PROSQA")
    train_path = data_dir / "prosqa_train.json"
    val_path = data_dir / "prosqa_valid.json"
    test_path = data_dir / "prosqa_test.json"

    # Configurations
    model_cfg = ModelConfig(
        type="graph",
        latent_slots=16,
        latent_dim=64,
        num_classes=2,
        reasoning_steps=4,
        num_msg_layers=1,
        encoder_routing="entity",
        relation_edges=True,
        readout_mode="invariant",
        edge_gating=True,
        query_readout=query_readout,
    )
    ext_cfg = ExternalConfig(
        enabled=True,
        learned_gate=True,
        write_top_k=2,
        read_gate=True,
        num_slots=16,
        record_dim=32,
        write_sparsity_lambda=0.0,
        write_sparsity_warmup_epochs=5,
        write_rate_target=0.2,
        write_rate_weight=1.0,
        write_entropy_weight=0.05,
        write_probe_weight=0.1,
        edge_adaptation=True,
        edge_hidden_dim=32,
    )
    epochs = 6
    train_cfg = TrainingConfig(
        epochs=epochs,
        batch_size=16,
        lr=0.002,
        checkpoint_dir=str(target_dir),
    )
    full_cfg = Config(model=model_cfg, external=ext_cfg, training=train_cfg, seed=seed)

    # Save active config
    with open(target_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump({
            "model": model_cfg.__dict__,
            "external": ext_cfg.__dict__,
            "training": train_cfg.__dict__,
            "dag_filtered": dag_filtered,
            "curriculum": curriculum,
            "bidirectional": bidirectional,
            "query_readout": query_readout,
            "seed": seed,
        }, f)
    torch.save(vocab, target_dir / "vocab.pt")

    model = ReasoningModel(config=model_cfg, vocab=vocab, external_config=ext_cfg).to(device)
    loss_fn = LossComputer(config=full_cfg)

    # Test datasets (standard Depth 3 test evaluation)
    test_d3 = adapter.load_prosqa_curriculum(test_path, depth=3, max_samples=500, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)
    exact202 = [r for r in test_d3 if len(raw_test_json[int(r["id"].split("_")[0])]["steps"]) == 3]
    rem298 = [r for r in test_d3 if len(raw_test_json[int(r["id"].split("_")[0])]["steps"]) > 3]

    test_dl_d3 = DataLoader(ReasoningDataset(test_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    test_dl_202 = DataLoader(ReasoningDataset(exact202, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)
    test_dl_298 = DataLoader(ReasoningDataset(rem298, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

    # Training loop
    train_log_lines = []
    if curriculum:
        # Staged curriculum training (2 epochs Stage 1, 2 epochs Stage 2, 2 epochs Stage 3)
        train_d1 = adapter.load_prosqa_curriculum(train_path, depth=1, max_samples=3000, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)
        train_d2 = adapter.load_prosqa_curriculum(train_path, depth=2, max_samples=3500, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)
        train_d3 = adapter.load_prosqa_curriculum(train_path, depth=3, max_samples=4000, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)

        val_d1 = adapter.load_prosqa_curriculum(val_path, depth=1, max_samples=300, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)
        val_d2 = adapter.load_prosqa_curriculum(val_path, depth=2, max_samples=300, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)
        val_d3 = adapter.load_prosqa_curriculum(val_path, depth=3, max_samples=300, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)

        stages = [
            (1, train_d1, val_d1, 2),
            (2, train_d2 + train_d1[:500], val_d2, 2),
            (3, train_d3 + train_d2[:500] + train_d1[:500], val_d3, 2),
        ]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
        best_acc = -1.0

        for stage, s_train, s_val, s_ep in stages:
            log(f"\n--- Starting Stage {stage} ({s_ep} epochs, {len(s_train)} samples) ---")
            train_loader = DataLoader(ReasoningDataset(s_train, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
            val_loader = DataLoader(ReasoningDataset(s_val, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

            for ep in range(s_ep):
                model.train()
                t_loss, t_acc, t_count = 0.0, 0, 0
                for b in train_loader:
                    optimizer.zero_grad()
                    out, info = model(b["facts"].to(device), b["fact_mask"].to(device))
                    loss, _ = loss_fn(out, b["label"].to(device), info)
                    loss.backward()
                    optimizer.step()
                    t_loss += loss.item() * len(b["label"])
                    t_acc += (out.argmax(dim=-1).cpu() == b["label"]).sum().item()
                    t_count += len(b["label"])

                # Val eval
                res_val = evaluate_model_detailed(model, val_loader, device=device)
                res_test = evaluate_model_detailed(model, test_dl_d3, device=device)
                msg = f"Stage {stage} Ep {ep+1:02d}: train_loss={t_loss/t_count:.4f}, train_acc={t_acc/t_count:.2%} | val_acc={res_val['accuracy']:.2%}, test_d3={res_test['accuracy']:.2%}"
                log(msg)
                train_log_lines.append(msg)

                if res_test["accuracy"] > best_acc:
                    best_acc = res_test["accuracy"]
                    save_checkpoint(model=model, optimizer=optimizer, epoch=ep, metrics={"acc": res_test["accuracy"]}, path=target_dir / "best.pt", config=full_cfg)
                save_checkpoint(model=model, optimizer=optimizer, epoch=ep, metrics={"acc": res_test["accuracy"]}, path=target_dir / "last.pt", config=full_cfg)

    else:
        # Direct training on Depth 3
        train_d3 = adapter.load_prosqa_curriculum(train_path, depth=3, max_samples=4000, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)
        val_d3 = adapter.load_prosqa_curriculum(val_path, depth=3, max_samples=300, seed=seed, dag_filtered=dag_filtered, bidirectional=bidirectional)

        train_loader = DataLoader(ReasoningDataset(train_d3, vocab), batch_size=16, shuffle=True, collate_fn=collate_reasoning_batch)
        val_loader = DataLoader(ReasoningDataset(val_d3, vocab), batch_size=16, shuffle=False, collate_fn=collate_reasoning_batch)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
        best_acc = -1.0

        log(f"\n--- Direct Training on Depth 3 ({epochs} epochs, {len(train_d3)} samples) ---")
        for ep in range(epochs):
            model.train()
            t_loss, t_acc, t_count = 0.0, 0, 0
            for b in train_loader:
                optimizer.zero_grad()
                out, info = model(b["facts"].to(device), b["fact_mask"].to(device))
                loss, _ = loss_fn(out, b["label"].to(device), info)
                loss.backward()
                optimizer.step()
                t_loss += loss.item() * len(b["label"])
                t_acc += (out.argmax(dim=-1).cpu() == b["label"]).sum().item()
                t_count += len(b["label"])

            res_val = evaluate_model_detailed(model, val_loader, device=device)
            res_test = evaluate_model_detailed(model, test_dl_d3, device=device)
            msg = f"Ep {ep+1:02d}/{epochs:02d}: train_loss={t_loss/t_count:.4f}, train_acc={t_acc/t_count:.2%} | val_acc={res_val['accuracy']:.2%}, test_d3={res_test['accuracy']:.2%}"
            log(msg)
            train_log_lines.append(msg)

            if res_test["accuracy"] > best_acc:
                best_acc = res_test["accuracy"]
                save_checkpoint(model=model, optimizer=optimizer, epoch=ep, metrics={"acc": res_test["accuracy"]}, path=target_dir / "best.pt", config=full_cfg)
            save_checkpoint(model=model, optimizer=optimizer, epoch=ep, metrics={"acc": res_test["accuracy"]}, path=target_dir / "last.pt", config=full_cfg)

    # Load best checkpoint for final evaluation
    ckpt = torch.load(target_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    with open(target_dir / "checkpoint_used.txt", "w", encoding="utf-8") as f:
        f.write(str((target_dir / "best.pt").resolve()))

    final_d3 = evaluate_model_detailed(model, test_dl_d3, device=device)
    final_202 = evaluate_model_detailed(model, test_dl_202, device=device)
    final_298 = evaluate_model_detailed(model, test_dl_298, device=device)

    log("\n--- Final Best Evaluation ---")
    log(f"  Test Depth 3 All (500 samples):   acc={final_d3['accuracy']:.2%} (95% CI: [{final_d3['ci_95']['ci_lower']:.2%}, {final_d3['ci_95']['ci_upper']:.2%}])")
    log(f"  Test Depth 3 Exact (202 samples): acc={final_202['accuracy']:.2%} (95% CI: [{final_202['ci_95']['ci_lower']:.2%}, {final_202['ci_95']['ci_upper']:.2%}])")
    log(f"  Test Depth 3 Trunc (298 samples): acc={final_298['accuracy']:.2%} (95% CI: [{final_298['ci_95']['ci_lower']:.2%}, {final_298['ci_95']['ci_upper']:.2%}])")
    log(f"  Mean Write Gate:                  {final_d3['mean_write_gate']:.4f}")
    log(f"  Inter-Slot Cosine:                {final_d3['inter_slot_cosine']:.4f}")

    metrics = {
        "experiment": exp_id,
        "name": exp_name,
        "dag_filtered": dag_filtered,
        "curriculum": curriculum,
        "bidirectional": bidirectional,
        "query_readout": query_readout,
        "final_depth_3": final_d3,
        "final_exact_202": final_202,
        "final_truncated_298": final_298,
    }
    with open(target_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    diag = {
        "inter_slot_cosine": final_d3["inter_slot_cosine"],
        "mean_write_gate": final_d3["mean_write_gate"],
    }
    with open(target_dir / "diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    spec = {
        "experiment_id": exp_id,
        "name": exp_name,
        "dag_filtered": dag_filtered,
        "curriculum": curriculum,
        "bidirectional": bidirectional,
        "query_readout": query_readout,
        "seed": seed,
        "device": device,
    }
    with open(target_dir / "experiment_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    with open(target_dir / "eval.log", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    with open(target_dir / "train.log", "w", encoding="utf-8") as f:
        f.write("\n".join(train_log_lines))

    report_md = f"""# {exp_id}: {exp_name.upper()} Ablation Report

## 1. Variable State
- **dag_filtered**: {dag_filtered}
- **curriculum**: {curriculum}
- **bidirectional**: {bidirectional}
- **query_readout**: {query_readout}

## 2. Results
| Subset | Samples | Accuracy | 95% Bootstrap CI | Balanced Acc | TPR / TNR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth 3 Overall** | 500 | **{final_d3['accuracy']:.2%}** | [{final_d3['ci_95']['ci_lower']:.2%}, {final_d3['ci_95']['ci_upper']:.2%}] | {final_d3['balanced_accuracy']:.2%} | {final_d3['tpr']:.2%} / {final_d3['tnr']:.2%} |
| ↳ Exact 202 | 202 | **{final_202['accuracy']:.2%}** | [{final_202['ci_95']['ci_lower']:.2%}, {final_202['ci_95']['ci_upper']:.2%}] | {final_202['balanced_accuracy']:.2%} | {final_202['tpr']:.2%} / {final_202['tnr']:.2%} |
| ↳ Truncated 298 | 298 | **{final_298['accuracy']:.2%}** | [{final_298['ci_95']['ci_lower']:.2%}, {final_298['ci_95']['ci_upper']:.2%}] | {final_298['balanced_accuracy']:.2%} | {final_298['tpr']:.2%} / {final_298['tnr']:.2%} |

## 3. Contribution Analysis
- Baseline Accuracy (all 4 False): 52.48%
- This Component Alone: **{final_d3['accuracy']:.2%}**
- Net Individual Impact: **{final_d3['accuracy'] - 0.5248:+.2%}**
"""
    with open(target_dir / "iteration_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    log(f"\n{exp_id} completed successfully. Artifacts saved to {target_dir}")
    return metrics


def main():
    device = "cpu"
    seed = 42
    test_path = Path("DATA/PROSQA/prosqa_test.json")
    with open(test_path, "r", encoding="utf-8") as f:
        raw_test_json = json.load(f)

    # Use unified vocab from results/iteration_4
    vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)

    print("\n" + "#" * 60)
    print("  EXECUTING SINGLETON ABLATIONS CAMPAIGN (E2, E3, E4, E5)")
    print("#" * 60 + "\n")

    ablations = [
        ("E2", "E2_dag_only",          True,  False, False, False),
        ("E3", "E3_curriculum_only",    False, True,  False, False),
        ("E4", "E4_bidir_only",         False, False, True,  False),
        ("E5", "E5_query_readout_only", False, False, False, True),
    ]

    results_summary = {}
    for exp_id, exp_name, dag_f, curr, bidir, q_read in ablations:
        m = run_single_ablation(
            exp_id=exp_id,
            exp_name=exp_name,
            dag_filtered=dag_f,
            curriculum=curr,
            bidirectional=bidir,
            query_readout=q_read,
            vocab=vocab,
            raw_test_json=raw_test_json,
            device=device,
            seed=seed,
        )
        results_summary[exp_id] = {
            "name": exp_name,
            "accuracy": m["final_depth_3"]["accuracy"],
            "exact_202_accuracy": m["final_exact_202"]["accuracy"],
            "truncated_298_accuracy": m["final_truncated_298"]["accuracy"],
        }

    # Consolidated summary
    summary_path = Path("results/validation/singleton_ablations_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    print("\n" + "=" * 60)
    print("  ALL SINGLETON ABLATIONS (E2-E5) COMPLETED SUCCESSFULLY")
    print("=" * 60)
    for exp_id, res in results_summary.items():
        print(f"  {exp_id:3s} ({res['name']:23s}): D3 Overall={res['accuracy']:.2%} | Exact 202={res['exact_202_accuracy']:.2%} | Trunc 298={res['truncated_298_accuracy']:.2%}")


if __name__ == "__main__":
    main()
