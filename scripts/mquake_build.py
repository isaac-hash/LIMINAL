"""Fresh held-out memory sets from MQuAKE-CF-3k-v2 (MIT): contexts of numbered facts where edits come after the facts
they replace; multi-hop questions (the case's question, post-edit answer) and single-hop ones (the edited fact).
Cases whose questions appear in the MemoryAgentBench sets used for development are excluded."""
import glob, json, random

d = json.load(open("results/mquake/cf3k_v2.json"))
used = set()
for f in glob.glob("results/mab/fc_*.json"):
    used |= {x["question"].strip().lower() for x in json.load(open(f))}
pool = [c for c in d if not ({q.strip().lower() for q in c["questions"]} | {r["question"].strip().lower() for r in c["requested_rewrite"]}) & used]
rng = random.Random(2027); rng.shuffle(pool)
rule = ("Note: the numbered facts below may conflict. A later fact replaces an earlier one about the same thing. "
        "Treat every fact as true for these questions, even if it contradicts real-world knowledge.")


def fact(h):
    return f"{h['cloze'].strip()} {h['answer'].strip()}."


out = {"mquake_mh": [], "mquake_sh": []}
for k in range(10):
    cases = pool[k * 10:(k + 1) * 10]
    filler = pool[1000 + k * 40:1000 + (k + 1) * 40]   # 40 other cases per context: distractor facts and edits
    old = list(dict.fromkeys(fact(h) for c in cases + filler for h in c["single_hops"]))
    new = list(dict.fromkeys(fact(h) for c in cases + filler for h in c["new_single_hops"] if fact(h) not in old))
    rng.shuffle(old); rng.shuffle(new)
    facts = old + new                      # every edit comes after the facts it replaces
    sessions = [[{"role": "user", "content": rule}]] + [[{"role": "user", "content": f"Fact {i}: {f}"}] for i, f in enumerate(facts)]
    base = {"question_date": "", "haystack_dates": [""] * len(sessions), "haystack_sessions": sessions}
    for j, c in enumerate(cases):
        gold = c["new_answer"] + (f" (also accepted: {', '.join(c['new_answer_alias'][:4])})" if c["new_answer_alias"] else "")
        out["mquake_mh"].append({"question_id": f"mqmh_{k}_{j}", "question_type": "mquake_mh", "question": c["questions"][0],
                                 "answer": gold, **base})
        r = c["requested_rewrite"][0]
        out["mquake_sh"].append({"question_id": f"mqsh_{k}_{j}", "question_type": "mquake_sh", "question": r["question"],
                                 "answer": r["target_new"]["str"], **base})
json.dump(out["mquake_mh"] + out["mquake_sh"], open("results/mquake/heldout.json", "w"))
print(len(pool), "eligible cases;", {k: len(v) for k, v in out.items()}, "facts per context ~", len(sessions) - 1)
