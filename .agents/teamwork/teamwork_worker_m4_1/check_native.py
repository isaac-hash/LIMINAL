import json
from pathlib import Path

data_dir = Path("DATA/PROSQA")
train = json.load(open(data_dir / "prosqa_train.json"))
test = json.load(open(data_dir / "prosqa_test.json"))

train_3 = [x for x in train if len(x["steps"]) == 3]
test_3 = [x for x in test if len(x["steps"]) == 3]

print(f"Train 3-hop count: {len(train_3)}")
print(f"Test 3-hop count: {len(test_3)}")

# Check question format of train_3 vs test_3
print("Train 3 question:", train_3[0]["question"].split(".")[-1])
print("Test 3 question:", test_3[0]["question"].split(".")[-1])
print("Train 3 target symbol:", train_3[0]["idx_to_symbol"][train_3[0]["target"]])
print("Test 3 target symbol:", test_3[0]["idx_to_symbol"][test_3[0]["target"]])
