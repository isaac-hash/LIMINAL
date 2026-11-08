import sys
sys.path.insert(0, ".")
import json
import re

with open("DATA/PROSQA/prosqa_test.json") as f:
    raw_te = json.load(f)

exact202 = [ex for ex in raw_te if len(ex.get("steps", [])) == 3]
rem298   = [ex for ex in raw_te if len(ex.get("steps", [])) > 3]

def check_fell_through(examples, name):
    fell_through = 0
    for ex in examples:
        q = ex.get("question", "")
        raw_sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", q) if s.strip()]
        for sent in raw_sentences:
            if "?" in sent:
                m = re.match(r"^Is\s+[A-Za-z]+\s+a\s+[A-Za-z]+\s+or\s+[A-Za-z]+\?", sent, re.IGNORECASE)
                if not m:
                    fell_through += 1
                    print(f"[{name}] Question fell through: '{sent}'")
    print(f"[{name}] Total fell through: {fell_through}/{len(examples)}")

check_fell_through(exact202, "Exact 202")
check_fell_through(rem298, "Remaining 298")
