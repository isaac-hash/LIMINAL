"""LongMemEval-S knowledge-update (78 questions, ~48 sessions / ~120k tokens each): keep the K sessions most relevant to
the question (BM25 over session text, pure Python), in their original order and with their dates, the way a memory
system retrieves before it reasons. Writes the reduced set for memory_v2.py and reports retrieval recall of the
answer sessions (LongMemEval marks them)."""
import json, math, re, sys
from collections import Counter

src, dst, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
STOP = set("the a an and or of to in on for with is are was were i my me you your it this that what how do did does have has".split())
tok = lambda t: [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 1]  # noqa: E731
data = json.load(open(src)); out = []; hits = []
for q in data:
    docs = [tok(" ".join(t["content"] for t in s)) for s in q["haystack_sessions"]]
    N = len(docs); avg = sum(map(len, docs)) / max(N, 1); df = Counter(w for d in docs for w in set(d))
    qt = tok(q["question"])
    def bm25(d):
        tf = Counter(d)
        return sum(math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(d) / avg))
                   for w in qt if w in tf)
    top = sorted(sorted(range(N), key=lambda i: -bm25(docs[i]))[:K])
    ids = q["haystack_session_ids"]; ans = set(q.get("answer_session_ids") or [])
    hits.append(sum(ids[i] in ans for i in top) / max(len(ans), 1))
    out.append({**q, "haystack_sessions": [q["haystack_sessions"][i] for i in top],
                "haystack_dates": [q["haystack_dates"][i] for i in top], "haystack_session_ids": [ids[i] for i in top]})
json.dump(out, open(dst, "w"))
print(f"{len(out)} questions, top {K} of ~{N} sessions; answer-session recall {sum(hits)/len(hits):.3f}; all answer sessions kept in {sum(h == 1 for h in hits)}/{len(hits)}")
