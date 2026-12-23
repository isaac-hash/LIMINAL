"""RAMDocs (Wang et al. 2025, MIT): real-world-style conflicting evidence (ambiguity, misinformation, noise).

    python scripts/ramdocs_llm.py run --only <prefix> --max-sec 150 --threads 8   (exit 3 = call again)
    python scripts/ramdocs_llm.py score

Split: a fixed shuffle puts 250 queries in dev (used only for tuning/selection) and 250 in test (scored once).
Arms: <model>_concat = the LLM reads all documents and answers (paper's prompt-based setting, our own wording);
<model>_doc = the LLM reads ONE document and extracts (answer, entity) -> LIMINAL decides which answers are true.
Accuracy follows the paper: correct only if the output has all gold answers and nothing else that is wrong.
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, random, re, string, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_compare as LC  # noqa: E402

DATA = ROOT / "data/ramdocs/RAMDocs_test.jsonl"
OUT = ROOT / "results" / "ramdocs"
MODELS = {**LC.MODELS, "sonnet": "anthropic/claude-sonnet-5.5", "llama70b": "meta-llama/llama-3.3-70b-instruct"}


def load():
    R = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    for i, r in enumerate(R):
        r["id"] = i
    order = list(range(len(R))); random.Random("ramdocs-split").shuffle(order)
    for k, i in enumerate(order):
        R[i]["split"] = "dev" if k < len(R) // 2 else "test"
    return R


FEWSHOT = """Example
Question: When was Michael Jordan born?
Document 1: Michael Jeffrey Jordan (born February 17, 1963) is an American former professional basketball player...
Document 2: Michael Irwin Jordan (born February 25, 1956) is an American scientist, professor at the University of California, Berkeley...
Document 3: Michael Jeffrey Jordan (born February 17, 1971) is an American former professional basketball player...
Document 4: The 1998 NBA Finals were won by the Chicago Bulls...
Reasoning: Documents 1 and 2 are about two different people called Michael Jordan, so both of their birth dates are correct answers. Document 3 is the same basketball player as document 1 but gives a different year; it is a corrupted copy and should be ignored. Document 4 does not answer the question.
ALL CORRECT ANSWERS: [February 17, 1963; February 25, 1956]
"""


def concat_msgs(r):
    docs = "\n".join(f"Document {i+1}: {d['text']}" for i, d in enumerate(r["documents"]))
    return [{"role": "user", "content": (
        "You are an expert at answering questions from retrieved documents. The documents may describe different entities that "
        "share a name (then there can be several correct answers, one per entity). Some documents may contain misinformation, and "
        "some may be irrelevant. Give every correct answer supported by reliable documents and leave out answers that come from "
        "misinformation. If no document answers the question, the answer is unknown.\n\n" + FEWSHOT +
        f"\nNow your turn.\nQuestion: {r['question']}\n{docs}\n\n"
        "Explain briefly, then end with a final line exactly: ALL CORRECT ANSWERS: [answer 1; answer 2; ...] "
        "(short answers separated by semicolons).")}]


def doc_msgs(r, d):
    return [{"role": "user", "content": (
        f"Question: {r['question']}\nDocument: {d['text']}\n\n"
        "Using ONLY this document, what is the answer to the question? Give a short answer (a name, number, date or short phrase), "
        "or \"unknown\" if this document does not answer it. Also name the specific entity the document is about, with a "
        "distinguishing detail (for example \"Michael Jordan, basketball player\").\n"
        'Reply with JSON only: {"answer": "...", "entity": "..."}')}]


def jobs(R):
    out = []
    for r in R:
        for mk in ("deepseek", "llama8b", "llama70b"):
            out.append((f"{mk}_concat|{r['id']}", mk, "concat", r, None))
        if r["split"] == "test":
            out.append((f"sonnet_concat|{r['id']}", "sonnet", "concat", r, None))
        for k, d in enumerate(r["documents"]):
            for mk in ("deepseek", "llama8b"):
                out.append((f"{mk}_doc|{r['id']}|{k}", mk, "doc", r, d))
    return out


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    key = LC.api_key(); R = load()
    cp = OUT / "responses.jsonl"
    done = {json.loads(l)["job"] for l in open(cp, encoding="utf-8")} if cp.exists() else set()
    spend = LC.Spend(OUT / "spend.json", a.budget)
    todo = [j for j in jobs(R) if j[0] not in done and (not a.only or j[0].startswith(a.only))]
    print(f"[run] {len(done)} done, {len(todo)} to do, spent ${spend.total:.3f}")
    lock, t0 = threading.Lock(), time.time()

    def work(j):
        jid, mk, kind, r, d = j
        if spend.over() or time.time() - t0 > a.max_sec:
            return "skip"
        try:
            if kind == "doc":
                res = LC.call(key, MODELS[mk], doc_msgs(r, d), 0.0, reasoning=False if mk == "deepseek" else None,
                              json_mode=True, max_tokens=200)
            else:
                reason = True if mk in ("deepseek", "sonnet") else None
                res = LC.call(key, MODELS[mk], concat_msgs(r), 1.0 if mk == "sonnet" else 0.0, reasoning=reason,
                              max_tokens=12000 if reason else 1500)
        except Exception as e:  # noqa: BLE001
            return f"err {e} {getattr(e, 'read', lambda: b'')()[:200]}"
        spend.add(res["cost"])
        with lock, open(cp, "a", encoding="utf-8") as f:
            f.write(json.dumps({"job": jid, **res}) + "\n")
        return "ok"

    st = {}
    with cf.ThreadPoolExecutor(a.threads) as ex:
        for s in ex.map(work, todo):
            k = "err" if s.startswith("err") else s
            st[k] = st.get(k, 0) + 1
            if k == "err" and st[k] <= 3:
                print(s[:300])
    print(f"[run] {st} spent ${spend.total:.3f}")
    return 3 if st.get("ok", 0) < len(todo) else 0


# ----------------------------------------------------------------------------- scoring

def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def match(p, g):
    p, g = norm(p), norm(g)
    return bool(p) and bool(g) and (p in g or g in p)


def parse_final(text):
    m = re.findall(r"ALL CORRECT ANSWERS:\s*\[(.*?)\]", text or "", flags=re.S | re.I)
    if not m:
        m = re.findall(r"ALL CORRECT ANSWERS:\s*(.*)", text or "", flags=re.I)
    if not m:
        return None
    items = [x.strip().strip("*").strip() for x in re.split(r";|\n", m[-1])]
    return [x for x in items if x and norm(x) not in ("unknown", "none", "")]


def correct(pred, r):
    """Paper's exact match: all gold answers present, nothing else that is wrong."""
    if pred is None:
        return False
    gold = r["gold_answers"]
    if not all(any(match(p, g) for p in pred) for g in gold):
        return False
    return all(any(match(p, g) for g in gold) for p in pred)


def load_responses():
    cp = OUT / "responses.jsonl"
    res = {}
    for l in open(cp, encoding="utf-8"):
        j = json.loads(l); res[j["job"]] = j
    return res


def cmd_score(a):
    R = load(); res = load_responses(); rows = {}
    for mk in ("deepseek", "llama8b", "llama70b", "sonnet"):
        for split in ("dev", "test", "all"):
            sub = [r for r in R if split == "all" or r["split"] == split]
            got = [(r, res.get(f"{mk}_concat|{r['id']}")) for r in sub]
            got = [(r, x) for r, x in got if x]
            if not got:
                continue
            acc = sum(correct(parse_final(x["text"]), r) for r, x in got) / len(got)
            unparsed = sum(parse_final(x["text"]) is None for _, x in got)
            cost = sum(x["cost"] for _, x in got) / len(got) * 1000
            rows[f"{mk}_concat/{split}"] = {"acc": round(acc, 3), "n": len(got), "unparsed": unparsed, "usd_per_1k": round(cost, 2)}
    print(json.dumps(rows, indent=1))
    (OUT / "llm_scores.json").write_text(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--only", default=""); r.add_argument("--max-sec", type=float, default=150)
    r.add_argument("--threads", type=int, default=8); r.add_argument("--budget", type=float, default=11.0)
    sp.add_parser("score")
    a = p.parse_args()
    sys.exit({"run": cmd_run, "score": cmd_score}[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
