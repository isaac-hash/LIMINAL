import sys
from pathlib import Path
sys.path.insert(0, ".")
import json
from src.data.prontoqa_adapter import ProntoQAAdapter
from src.data.dataset import Vocabulary

adapter = ProntoQAAdapter()
cur = adapter.load_prosqa_curriculum('DATA/PROSQA/prosqa_test.json', depth=3)
v = Vocabulary()
v.build_from_records(cur)

for N in [8, 16, 24, 32]:
    collisions_01 = 0
    collisions_root0 = 0
    collisions_root1 = 0
    for c in cur:
        facts = c['input_facts']
        q0 = [f for f in facts if f['key'] == 'query_opt0'][0]
        q1 = [f for f in facts if f['key'] == 'query_opt1'][0]
        root_name = q0['entity']
        opt0_name = q0['op']
        opt1_name = q1['op']
        s_root = v.entities.get(root_name, -1) % N
        s_0 = v.entities.get(opt0_name, -1) % N
        s_1 = v.entities.get(opt1_name, -1) % N
        if s_0 == s_1:
            collisions_01 += 1
        if s_root == s_0:
            collisions_root0 += 1
        if s_root == s_1:
            collisions_root1 += 1
    print(f"N={N:2d}: opt0==opt1: {collisions_01}/{len(cur)} ({collisions_01/len(cur):.2%}), "
          f"root==opt0: {collisions_root0}/{len(cur)} ({collisions_root0/len(cur):.2%}), "
          f"root==opt1: {collisions_root1}/{len(cur)} ({collisions_root1/len(cur):.2%})")
