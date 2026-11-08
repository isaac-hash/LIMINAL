import sys
sys.path.insert(0, ".")
import torch
from src.data.dataset import Vocabulary, ReasoningDataset, collate_reasoning_batch
from src.data.prontoqa_adapter import ProntoQAAdapter

vocab = torch.load("results/iteration_4/vocab.pt", weights_only=False)
adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum("DATA/PROSQA/prosqa_test.json", depth=3)
ex0 = cur[0]

N = 16
for f in ex0['input_facts']:
    if f['type'] == 'relation':
        src_token = f['entity']
        dst_token = f['key']
        src_id = vocab.entities.get(src_token)
        dst_id = vocab.entities.get(dst_token)
        if src_id is not None and dst_id is not None:
            s_slot = src_id % N
            d_slot = dst_id % N
            # Edge connects d_slot -> s_slot in message passing (receiver=s_slot, sender=d_slot)
            if (s_slot == 8 and d_slot == 9) or (s_slot == 8 and d_slot == 4):
                print(f"Edge to root (8) from sender {d_slot}: '{src_token}'(slot {s_slot}) <- '{dst_token}'(slot {d_slot}) | fact: {f}")
            if s_slot == 8 or d_slot == 8:
                print(f"  Any edge involving root slot 8: '{src_token}'(slot {s_slot}) -> '{dst_token}'(slot {d_slot}) | fact: {f}")
