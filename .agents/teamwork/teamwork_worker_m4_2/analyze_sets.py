import sys
sys.path.insert(0, ".")
import torch
import json
import re
from collections import Counter
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import _IS_A_RE
from src.models.model import ReasoningModel
from src.training.losses import LossComputer
from src.training.trainer import Trainer
from src.utils.config import Config, ModelConfig, ExternalConfig, TrainingConfig, set_seed
from torch.utils.data import DataLoader

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

# Let's inspect differences between exact202 and rem298:
exact202 = [ex for ex in raw_te if len(ex.get("steps", [])) == 3]
rem298   = [ex for ex in raw_te if len(ex.get("steps", [])) > 3]

# Check symbol lengths, fact counts, root types, etc.
def analyze_set(name, examples):
    print(f"\n===== Analyzing {name} (N={len(examples)}) =====")
    first_step_patterns = Counter()
    total_facts = []
    has_root_in_first_step = 0
    for ex in examples:
        steps = ex.get("steps", [])
        symbols = [s.lower() for s in ex.get("idx_to_symbol", [])]
        root_name = symbols[ex.get("root", 0)]
        target_name = symbols[ex.get("target", 0)]
        step0 = steps[0]
        # check if root_name is in step0
        if root_name in step0.lower():
            has_root_in_first_step += 1
            
        m0 = _IS_A_RE.match(step0)
        pattern = "IS_A" if m0 else "OTHER"
        first_step_patterns[pattern] += 1
        
        # count sentences in question
        q = ex.get("question", "")
        sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", q) if s.strip()]
        total_facts.append(len(sentences))
        
    print(f"Root in first step: {has_root_in_first_step}/{len(examples)}")
    print(f"First step patterns: {first_step_patterns}")
    print(f"Mean sentences in question: {sum(total_facts)/len(total_facts):.1f}")
    print(f"Example step 0: '{examples[0]['steps'][0]}'")
    print(f"Example step 1: '{examples[0]['steps'][1]}'")
    print(f"Example step 2: '{examples[0]['steps'][2]}'")

analyze_set("Exact 202", exact202)
analyze_set("Remaining 298", rem298)
