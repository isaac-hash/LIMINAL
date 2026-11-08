import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch

for i in [1, 2, 3, 4]:
    ckpt_path = Path(f"results/iteration_{i}/best.pt")
    if not ckpt_path.exists():
        print(f"Iteration {i}: Checkpoint missing!")
        continue
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    
    num_tensors = len(state_dict)
    total_params = sum(p.numel() for p in state_dict.values())
    stds = [p.float().std().item() for p in state_dict.values() if p.numel() > 1]
    means = [p.float().mean().item() for p in state_dict.values()]
    nans = any(torch.isnan(p).any().item() for p in state_dict.values())
    infs = any(torch.isinf(p).any().item() for p in state_dict.values())
    zeros = [k for k, p in state_dict.items() if (p == 0).all().item() and p.numel() > 1]
    
    mean_std = sum(stds) / len(stds) if stds else 0.0
    print(f"=== Iteration {i} Checkpoint Audit ===")
    print(f"Path: {ckpt_path}")
    print(f"Epoch: {ckpt.get('epoch', 'N/A')}")
    print(f"Val Acc: {ckpt.get('val_acc', ckpt.get('metrics', {}).get('val_acc', 'N/A'))}")
    print(f"Tensors: {num_tensors}, Total Parameters: {total_params:,}")
    print(f"Mean Parameter Std: {mean_std:.6f}")
    print(f"NaNs: {nans}, Infs: {infs}")
    print(f"All-zero non-scalar tensors: {zeros}")
    print()
