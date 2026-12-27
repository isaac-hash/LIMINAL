"""MemoryAgentBench Conflict_Resolution (FactConsolidation, MIT) -> the LongMemEval-style JSON memory_v2.py reads.
Each numbered fact is one session, in order; a first session states the benchmark's rule (later facts override earlier
ones; treat the facts as true even when they contradict real-world knowledge). Held-out: never used while building v2."""
import json, re, sys
import pandas as pd

src, dst, ids = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
d = pd.read_parquet(src)
out = []
for _, r in d.iterrows():
    tag = r["metadata"]["qa_pair_ids"][0].rsplit("_no", 1)[0]
    if tag not in ids:
        continue
    facts = re.findall(r"^\d+\. (.*)$", str(r["context"]), re.M)
    rule = ("Note: the numbered facts below may conflict. A later fact replaces an earlier one about the same thing. "
            "Treat every fact as true for these questions, even if it contradicts real-world knowledge.")
    sessions = [[{"role": "user", "content": rule}]] + [[{"role": "user", "content": f"Fact {i}: {f}"}] for i, f in enumerate(facts)]
    for k, (q, a) in enumerate(zip(r["questions"], r["answers"])):
        out.append({"question_id": f"{tag}_{k}", "question_type": tag, "question": q, "answer": str(list(a)[0]),
                    "question_date": "", "haystack_dates": [""] * len(sessions), "haystack_sessions": sessions})
json.dump(out, open(dst, "w")); print(len(out), "questions")
