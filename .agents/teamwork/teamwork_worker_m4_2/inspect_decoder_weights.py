import sys
sys.path.insert(0, ".")
import torch

ckpt = torch.load("results/iteration_4/best.pt", weights_only=False)
sd = ckpt["model_state_dict"]

fc1_w = sd["decoder.mlp.0.weight"] # [64, 320]
fc2_w = sd["decoder.mlp.2.weight"] # [2, 64]
print("decoder.mlp.0.weight norm by feature block (each 64 dim):")
# 320 is divided into 5 blocks of 64: [h_root, h_opt0, h_opt1, h_root - h_opt0, h_root - h_opt1]
for i, name in enumerate(["h_root", "h_opt0", "h_opt1", "diff0", "diff1"]):
    block = fc1_w[:, i*64:(i+1)*64]
    print(f"  {name:10s}: norm = {block.norm().item():.4f}")
