"""AMA-Bench (MIT; huggingface.co/datasets/AMA-bench/AMA-bench) -> memory_v2 JSON. An agent trajectory becomes
'sessions' of 10 steps ("Step i - action: ... / observation: ..."). Episodes over 100k tokens are left out (beyond
the reading-everything baseline's context). Episodes are split 30% dev / 70% test (seed 7); test is scored once.
Question types: A recall, B causal inference, C state updating, D state abstraction."""
import json, random
rows = [json.loads(l) for l in open("results/amabench/open_end_qa_set.jsonl")]
rows = [r for r in rows if r["total_tokens"] <= 100_000]
ids = sorted(r["episode_id"] for r in rows); random.Random(7).shuffle(ids)
dev = set(ids[: int(0.3 * len(ids))])
CUT = 1500   # characters per observation (very long page dumps are cut; the action is kept whole)
out = {"dev": [], "test": []}
for r in rows:
    steps = r["trajectory"]
    sessions = []
    for i in range(0, len(steps), 10):
        sessions.append([{"role": "user", "content": f"Step {s['turn_idx']} - action: {str(s.get('action'))[:CUT]}\n"
                          f"observation: {str(s.get('observation'))[:CUT]}"} for s in steps[i:i + 10]])
    for q in r["qa_pairs"]:
        out["dev" if r["episode_id"] in dev else "test"].append({
            "question_id": f"ama_{r['episode_id']}_{q['question_uuid'][:8]}", "question_type": f"ama_{q['type']}",
            "domain": r["domain"], "question": f"(About this agent run: {r['task'][:300]}) {q['question']}",
            "answer": q["answer"], "question_date": "", "haystack_dates": [f"steps {i * 10}-{i * 10 + 9}" for i in range(len(sessions))],
            "haystack_sessions": sessions})
for k, v in out.items():
    json.dump(v, open(f"results/amabench/{k}.json", "w"))
    import collections; print(k, len(v), collections.Counter(x["question_type"] for x in v), len({x['question_id'].split('_')[1] for x in v}), "episodes")
