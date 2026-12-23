"""When to call LIMINAL: routers over the saved RAMDocs answers (no new LLM calls except Sonnet on dev, already run).

    python scripts/ramdocs_router.py probs --part dev0..dev4|test0..test2   (LIMINAL probabilities: out-of-fold on dev, final models on test)
    python scripts/ramdocs_router.py eval                                    (pick routers on dev, score test once)
Routers send each question either to the LLM alone (it reads all documents) or to LLM-extracts + LIMINAL, using only
signals available at run time: how many distinct answers the per-document extraction found, whether near-copy
documents disagree, LIMINAL's confidence, and whether LIMINAL and the LLM agree. Cascades send unsure questions to Sonnet.
"""
from __future__ import annotations

import argparse, itertools, json, pickle, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import ramdocs_exp as X  # noqa: E402
import ramdocs_llm as M  # noqa: E402

OUT = ROOT / "results" / "ramdocs" / "router"
ALONE = {"deepseek": "deepseek", "llama8b": "llama8b"}


def cmd_probs(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"probs_{a.part}.pkl"
    if f.exists():
        print("[done]"); return 0
    G = X.graphs(); sel = json.loads((X.OUT / "sel_liminal.json").read_text())
    dev = [g for g in G if g["r"]["split"] == "dev"]; test = [g for g in G if g["r"]["split"] == "test"]
    if a.part.startswith("dev"):
        k = int(a.part[3:])
        ids = sorted({g["r"]["id"] for g in dev}); rng = np.random.default_rng(0); rng.shuffle(ids)
        fold = set(ids[k::5])                                     # same folds as ramdocs_exp cv
        tr = [g for g in dev if g["r"]["id"] not in fold]; ev = [g for g in dev if g["r"]["id"] in fold]
        model, _ = X.train("liminal", k, tr, sel["epochs"])
    else:
        s = int(a.part[4:]); ev = test
        model, _ = X.train("liminal", 100 + s, dev, sel["epochs"])  # same as ramdocs_exp final
    P = X.predict(model, ev)
    f.write_bytes(pickle.dumps({(g["r"]["id"], g["mk"]): p for g, p in zip(ev, P)}))
    print("[ok]", a.part, len(P)); return 0


def features(g, p, thr, alone_pred):
    n = len(g["cands"])
    conflict = any(t == "near_copy" and g["nodes"][s]["feat"][0] and g["nodes"][d]["feat"][0]
                   and not any(s in c["docs"] and d in c["docs"] for c in g["cands"]) for s, d, t, w in g["edges"])
    margin = min([abs(x - thr) for x in p] or [0.5])
    lim = X.answers(g, p, thr)
    agree = alone_pred is not None and len(lim) == len(alone_pred) and all(any(M.match(x, y) for y in alone_pred) for x in lim)
    return {"n_cands": n, "conflict": conflict, "margin": margin, "agree": agree, "lim": lim}


def table(split, probs, mk, R, res, thr):
    G = [g for g in X.graphs() if g["r"]["split"] == split and g["mk"] == mk]
    rows = []
    for g in G:
        r = g["r"]; p = probs[(r["id"], mk)]
        al = res[f"{ALONE[mk]}_concat|{r['id']}"]; alone = M.parse_final(al["text"])
        so = res.get(f"sonnet_concat|{r['id']}"); son = M.parse_final(so["text"]) if so else None
        f = features(g, p, thr, alone)
        ext_cost = sum(res[f"{mk}_doc|{r['id']}|{k}"]["cost"] for k in range(len(r["documents"])))
        rows.append({**f, "id": r["id"], "ok_alone": M.correct(alone, r), "ok_lim": M.correct(f["lim"], r),
                     "ok_son": M.correct(son, r), "c_ext": ext_cost, "c_alone": al["cost"], "c_son": so["cost"] if so else 0.0})
    return rows


def route(rows, name, tau=None):
    """returns (accuracy, usd per 1k questions, share sent to each arm)."""
    ok = cost = 0.0; share = {"alone": 0, "lim": 0, "son": 0}
    for x in rows:
        if name == "always_alone":
            arm, c = "alone", x["c_alone"]
        elif name == "always_liminal":
            arm, c = "lim", x["c_ext"]
        elif name == "conflict":            # extraction first; LLM alone only when the evidence does not conflict
            arm = "lim" if (x["conflict"] or x["n_cands"] >= 2) else "alone"; c = x["c_ext"] + (x["c_alone"] if arm == "alone" else 0)
        elif name == "confidence":          # extraction first; LIMINAL unless it is unsure
            arm = "lim" if x["margin"] >= tau else "alone"; c = x["c_ext"] + (x["c_alone"] if arm == "alone" else 0)
        elif name == "cascade_agree":       # both cheap answers; Sonnet only when they disagree
            arm = "lim" if x["agree"] else "son"; c = x["c_ext"] + x["c_alone"] + (x["c_son"] if arm == "son" else 0)
        elif name == "cascade_conf":        # LIMINAL; Sonnet only when LIMINAL is unsure
            arm = "lim" if x["margin"] >= tau else "son"; c = x["c_ext"] + (x["c_son"] if arm == "son" else 0)
        elif name == "always_sonnet":
            arm, c = "son", x["c_son"]
        ok += x["ok_" + arm]; cost += c; share[arm] += 1
    n = len(rows)
    return {"acc": round(ok / n, 3), "usd_per_1k": round(cost / n * 1000, 2), "share": {k: round(v / n, 2) for k, v in share.items()}}


def cmd_eval(a):
    R = M.load(); res = M.load_responses(); thr = json.loads((X.OUT / "sel_liminal.json").read_text())["thr"]
    dev = {}
    for k in range(5):
        dev.update(pickle.loads((OUT / f"probs_dev{k}.pkl").read_bytes()))
    report = {}
    for mk in ("deepseek", "llama8b"):
        drows = table("dev", dev, mk, R, res, thr)
        taus = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        best = {nm: max(taus, key=lambda t: route(drows, nm, t)["acc"] - (0.0 if "cascade" not in nm else 0.0)) for nm in ("confidence", "cascade_conf")}
        rep = {"dev": {}, "test": {}, "tau": best}
        for nm in ("always_alone", "always_liminal", "conflict", "confidence", "cascade_agree", "cascade_conf", "always_sonnet"):
            rep["dev"][nm] = route(drows, nm, best.get(nm))
        seeds = []
        for s in range(3):
            tp = pickle.loads((OUT / f"probs_test{s}.pkl").read_bytes())
            trows = table("test", tp, mk, R, res, thr)
            seeds.append({nm: route(trows, nm, best.get(nm)) for nm in rep["dev"]})
        for nm in rep["dev"]:
            rep["test"][nm] = {"acc": round(float(np.mean([s[nm]["acc"] for s in seeds])), 3),
                               "acc_seeds": [s[nm]["acc"] for s in seeds], "usd_per_1k": seeds[0][nm]["usd_per_1k"], "share": seeds[0][nm]["share"]}
        report[mk] = rep
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    for mk, rep in report.items():
        print(f"\n== {mk} (tau {rep['tau']})")
        for nm in rep["dev"]:
            print(f"{nm:16s} dev {rep['dev'][nm]['acc']:.3f}  test {rep['test'][nm]['acc']:.3f} {rep['test'][nm]['acc_seeds']}  ${rep['test'][nm]['usd_per_1k']:.2f}/1k  {rep['test'][nm]['share']}")
    return 0


def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["probs", "eval"]); p.add_argument("--part", default="dev0")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    sys.exit({"probs": cmd_probs, "eval": cmd_eval}[a.cmd](a) or 0)


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "ablation"):
    main()


def cascade_ablation():
    """Cascade: DeepSeek alone + a second cheap opinion; if they agree answer, else ask Sonnet. Which second opinion?"""
    from math import comb
    R = {r["id"]: r for r in M.load()}; res = M.load_responses(); thr = json.loads((X.OUT / "sel_liminal.json").read_text())["thr"]
    G = {(g["r"]["id"], g["mk"]): g for g in X.graphs()}; test = [i for i, r in R.items() if r["split"] == "test"]
    pa = lambda j: M.parse_final(res[j]["text"])  # noqa: E731
    same = lambda a, b: a is not None and b is not None and len(a) == len(b) and all(any(M.match(x, y) for y in b) for x in a)  # noqa: E731
    ext = lambda i: sum(res[f"deepseek_doc|{i}|{k}"]["cost"] for k in range(len(R[i]["documents"])))  # noqa: E731

    def maj(g):
        if not g["cands"]:
            return []
        top = max(len(c["docs"]) for c in g["cands"]); return [c["text"] for c in g["cands"] if len(c["docs"]) == top]
    gine = {int(k): v for k, v in json.loads((X.OUT / "pred_gine_deepseek.json").read_text()).items()}
    lim = [pickle.loads((OUT / f"probs_test{s}.pkl").read_bytes()) for s in range(3)]
    son = {i: M.correct(pa(f"sonnet_concat|{i}"), R[i]) for i in test}
    seconds = {"DeepSeek extracts + LIMINAL": (lambda i, s: X.answers(G[(i, "deepseek")], lim[s][(i, "deepseek")], thr), ext),
               "DeepSeek extracts + GINE (seed 0)": (lambda i, s: gine[i], ext),
               "DeepSeek extracts + majority vote": (lambda i, s: maj(G[(i, "deepseek")]), ext),
               "Llama-70B alone": (lambda i, s: pa(f"llama70b_concat|{i}"), lambda i: res[f"llama70b_concat|{i}"]["cost"])}
    out = {"sonnet_alone": {"acc": round(float(np.mean(list(son.values()))), 3),
                            "usd_per_1k": round(sum(res[f"sonnet_concat|{i}"]["cost"] for i in test) / 250 * 1000, 2)}}
    for name, (second, cost2) in seconds.items():
        accs, esc, costs = [], [], []
        for s in range(3):
            ok = e = c = 0.0; w = l = 0
            for i in test:
                a = pa(f"deepseek_concat|{i}"); x = second(i, s)
                c += res[f"deepseek_concat|{i}"]["cost"] + cost2(i)
                if same(a, x):
                    v = M.correct(x, R[i])
                else:
                    v = son[i]; e += 1; c += res[f"sonnet_concat|{i}"]["cost"]
                ok += v
                if s == 0:
                    w += bool(v and not son[i]); l += bool(son[i] and not v)
            accs.append(ok / 250); esc.append(e / 250); costs.append(c / 250 * 1000)
            if s == 0:
                n = w + l; p = min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n)
                vs = {"wins": w, "losses": l, "sign_test_p": round(p, 2)}
        out[name] = {"acc": round(float(np.mean(accs)), 3), "acc_seeds": [round(x, 3) for x in accs], "to_sonnet": round(float(np.mean(esc)), 2),
                     "usd_per_1k": round(float(np.mean(costs)), 2), "vs_sonnet_alone_seed0": vs}
    (OUT / "cascade_ablation.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "ablation":
    cascade_ablation()
