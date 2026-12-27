"""LoCoMo (CC BY-NC 4.0, research use) -> memory_v2 JSON. Held-out: never used while building memory v2.
Seeded sample of 50 questions each from single-hop (4), multi-hop (1) and adversarial / not-mentioned (5)."""
import json, random, re
d = json.load(open("results/locomo/locomo10.json")); rng = random.Random(2031)
pools = {4: [], 1: [], 5: []}
USED = set(json.load(open("results/locomo/used_ids.json")))
for x in d:
    c = x["conversation"]
    keys = sorted([k for k in c if re.fullmatch(r"session_\d+", k)], key=lambda k: int(k.split("_")[1]))
    sessions = [[{"role": "user", "content": f"{t['speaker']}: {t['text']}"} for t in c[k]] for k in keys]
    dates = [c.get(f"{k}_date_time", "") for k in keys]
    for i, q in enumerate(x["qa"]):
        cat = int(q["category"])
        if cat in pools:
            gold = "Not mentioned in the conversation." if cat == 5 else str(q["answer"])
            pools[cat].append({"question_id": f"locomo_{x['sample_id']}_{i}" + ("_abs" if cat == 5 else ""),
                               "question_type": {4: "locomo_single", 1: "locomo_multi", 5: "locomo_adversarial"}[cat],
                               "question": q["question"], "answer": gold, "question_date": "",
                               "haystack_dates": dates, "haystack_sessions": sessions})
out = []
for cat, p in pools.items():
    p = [x for x in p if x["question_id"] not in USED]; rng.shuffle(p); out += p[:{4: 200, 1: 100, 5: 500}[cat]]
json.dump(out, open("results/locomo/heldout5.json", "w")); print(len(out), {c: min({4: 200, 1: 100, 5: 500}[c], len(p)) for c, p in pools.items()})
