import sys
from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from test_curriculum import extract_clean_facts_from_ex, build_prosqa_curriculum_records
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.models.model import ReasoningModel
from src.utils.config import ModelConfig, ExternalConfig, TrainingConfig, Config, set_seed
from src.training.losses import LossComputer
from src.training.trainer import Trainer

set_seed(42)
data_dir = Path("DATA/PROSQA")

# Native Depth 3 test set
test_raw = json.load(open(data_dir / "prosqa_test.json"))
test_d3_records = []
for i, ex in enumerate(test_raw):
    if len(ex.get("steps", [])) != 3:
        continue
    facts, root_name, neg_target, q_opt0, q_opt1 = extract_clean_facts_from_ex(ex)
    symbols = [s.lower() for s in ex["idx_to_symbol"]]
    target_name = symbols[ex["target"]]
    
    # In test, the options are in the question: Is root_name a opt0 or opt1?
    # q_opt0 and q_opt1 were extracted from the question
    gt = 0 if q_opt0 == target_name else 1
    cur_facts = list(facts)
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt0", "value": 1, "op": q_opt0[:16]})
    cur_facts.append({"type": "attribute", "entity": root_name, "key": "query_opt1", "value": 1, "op": q_opt1[:16]})
    test_d3_records.append({
        "id": f"test_{i}",
        "task_family": "prosqa",
        "ground_truth": gt,
        "difficulty": {"num_hops": 3, "dataset": "prosqa"},
        "input_facts": cur_facts,
    })

print(f"Test Depth 3 count: {len(test_d3_records)}")
print(f"Test Depth 3 label dist: {Counter(r['ground_truth'] for r in test_d3_records)}")
