import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
import torch
import json

ckpt_path = Path("results/iteration_3/best.pt")
assert ckpt_path.exists(), "results/iteration_3/best.pt missing"

state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("Top-level keys:", list(state.keys()))
print("Epoch:", state.get("epoch"))
print("Val acc:", state.get("val_acc"))

model_sd = state["model_state_dict"]
print(f"Total model tensors: {len(model_sd)}")

nan_count = 0
inf_count = 0
zero_tensors = []
gate_tensors = []

for name, tensor in model_sd.items():
    if not isinstance(tensor, torch.Tensor):
        continue
    t_nan = int(torch.isnan(tensor).sum().item())
    t_inf = int(torch.isinf(tensor).sum().item())
    nan_count += t_nan
    inf_count += t_inf
    norm = float(tensor.float().norm().item())
    if norm == 0.0:
        zero_tensors.append(name)
    if "write_controller" in name or "gate_net" in name:
        gate_tensors.append((name, list(tensor.shape), norm))

print(f"Total NaNs: {nan_count}")
print(f"Total Infs: {inf_count}")
print(f"Zero-norm tensors ({len(zero_tensors)}): {zero_tensors}")

print("\nWrite controller tensors:")
for name, shape, norm in gate_tensors:
    print(f"  {name}: shape={shape}, norm={norm:.6f}")

# Check optimizer state
opt_sd = state.get("optimizer_state_dict", {})
param_groups = opt_sd.get("param_groups", [])
print(f"\nOptimizer param groups: {len(param_groups)}")
if param_groups:
    params_list = param_groups[0].get("params", [])
    print(f"Params count in group 0: {len(params_list)}")
    opt_states = opt_sd.get("state", {})
    print(f"Optimizer states tracked: {len(opt_states)}")
    # Check shapes of states tracked in optimizer
    tracked_shapes = [list(opt_states[pid]["exp_avg"].shape) for pid in opt_states if "exp_avg" in opt_states[pid]]
    print(f"Sample tracked shapes in optimizer (first 5 and last 5):")
    for s in tracked_shapes[:5]:
        print("  ", s)
    print("   ...")
    for s in tracked_shapes[-5:]:
        print("  ", s)


# Check loss state if present
loss_sd = state.get("loss_state_dict")
if loss_sd is not None:
    print(f"Loss state dict: {list(loss_sd.keys())}")
else:
    print("Loss state dict: None (not saved directly or in model)")

# Check metrics.json
metrics_json_path = Path("results/iteration_3/metrics.json")
if metrics_json_path.exists():
    with open(metrics_json_path, "r") as f:
        metrics_data = json.load(f)
    print(f"\nmetrics.json epochs count: {len(metrics_data)}")
    print("Epoch 0 metrics:", metrics_data[0] if metrics_data else None)
    print("Epoch 9 metrics:", metrics_data[-1] if len(metrics_data) >= 10 else None)
