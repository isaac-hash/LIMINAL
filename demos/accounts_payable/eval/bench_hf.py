"""Independent benchmark: DevLCodes/three-way-matching-dataset (Hugging Face, MIT), test split, 500 cases.

    python demos/accounts_payable/eval/bench_hf.py read  [--limit N] [--budget 2.0]   # DeepSeek reads, cached
    python demos/accounts_payable/eval/bench_hf.py score                               # standard matcher vs labels

Documents are read by the same reader as the demo. The document's role comes from how it arrived (file name: PO-...,
GRN-..., else a vendor invoice), as an AP inbox would know it. Scored against the dataset's tolerance_verdict.
"""
from __future__ import annotations

import argparse, collections, concurrent.futures as cf, json, os, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ap import extract as X, standard as S  # noqa: E402

DATA = ROOT / "DATA" / "three_way_hf"
OUT = ROOT / "results" / "ap_hf"; OUT.mkdir(parents=True, exist_ok=True)
READS = OUT / "reads.jsonl"; LOCK = threading.Lock()


def key():
    k = os.environ.get("OPENROUTER_API_KEY")
    env = Path(os.environ.get("LIMINAL_ENV", ROOT / "_confidence_exp" / ".env"))
    if not k and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"')
    if not k:
        raise SystemExit("no OPENROUTER_API_KEY")
    return k


def role(fname):
    f = fname.upper()
    return "po" if f.startswith("PO-") else "grn" if f.startswith("GRN-") else "invoice"


def cases():
    return [json.loads(l) for l in open(DATA / "cases_test.jsonl")]


def docs_index():
    return {d["file_path"]: d for d in map(json.loads, open(DATA / "documents_test.jsonl"))}


def done():
    out = {}
    if READS.exists():
        for l in open(READS, encoding="utf-8"):
            j = json.loads(l); out[j["file_path"]] = j
    return out


def read(a):
    k = key(); have = done(); idx = docs_index()
    todo = [p for c in cases()[: a.limit or None] for p in c["file_paths"] if p not in have]
    spent = sum(j.get("cost", 0) for j in have.values()); t0 = time.time()
    print(len(todo), "to read; spent so far $%.3f" % spent, flush=True)

    def work(p):
        nonlocal spent
        if spent > a.budget or time.time() - t0 > a.max_sec:
            return 0
        f = DATA / p
        if not f.exists():
            return 0
        try:
            out = X.extract(X.load(f.name, f.read_bytes(), role(f.name)), k)
        except Exception as e:  # noqa: BLE001
            print("fail", p, str(e)[:120], flush=True); return 0
        out.update(file_path=p, render_mode=idx[p]["render_mode"])
        with LOCK:
            spent += out["cost"]
            with open(READS, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(out) + "\n")
        return 1
    with cf.ThreadPoolExecutor(a.threads) as ex:
        n = sum(ex.map(work, todo))
    print("read", n, "spent $%.3f" % spent, "left", len(todo) - n, flush=True)


def score(a):
    have = done(); rows = []; per = collections.defaultdict(lambda: [0, 0]); conf = collections.Counter()
    for c in cases():
        if not all(p in have for p in c["file_paths"]):
            continue
        r = S.match([have[p] for p in c["file_paths"]])
        truth, got = c["tolerance_verdict"], r["verdict"]
        ok = got == truth
        per[c["scenario"]][0] += ok; per[c["scenario"]][1] += 1
        pay_t, pay_g = truth in S.APPROVE, got in S.APPROVE
        conf[("pay" if pay_t else "stop", "pay" if pay_g else "stop")] += 1
        rows.append({"case": c["case_id"], "scenario": c["scenario"], "truth": truth, "got": got, "ok": ok,
                     "issues": r["issues"][:4], "note": c["primary_discrepancy_note"],
                     "modes": [have[p]["render_mode"] for p in c["file_paths"]]})
    n = len(rows)
    res = {"n": n, "verdict_accuracy": round(sum(r["ok"] for r in rows) / max(1, n), 3),
           "pay_decision": {"right": conf[("pay", "pay")] + conf[("stop", "stop")],
                            "paid_but_should_stop": conf[("stop", "pay")], "stopped_but_should_pay": conf[("pay", "stop")]},
           "by_scenario": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())},
           "reading_cost_usd": round(sum(j.get("cost", 0) for j in have.values()), 3)}
    (OUT / "standard_results.json").write_text(json.dumps(res, indent=1))
    (OUT / "standard_rows.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(res, indent=1))
    if a.show:
        for r in [r for r in rows if not r["ok"]][: a.show]:
            print("--", r["case"], r["scenario"], "| truth", r["truth"], "| got", r["got"], "|", r["modes"])
            print("   note:", r["note"][:150]); [print("   issue:", i) for i in r["issues"]]


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("read"); r.add_argument("--limit", type=int, default=0); r.add_argument("--budget", type=float, default=2.0)
    r.add_argument("--threads", type=int, default=12); r.add_argument("--max-sec", type=float, default=160)
    s = sp.add_parser("score"); s.add_argument("--show", type=int, default=0)
    a = p.parse_args(); {"read": read, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
