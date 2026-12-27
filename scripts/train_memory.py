"""Phase 3 of the memory fix: fine-tune decide-2 on agent-memory worlds (correlated staleness), keeping its skills.

    python scripts/train_memory.py --seed 0 --time-budget 150      # exit 3 = call again (resumable)

Each epoch mixes three kinds of worlds, 1/3 each:
  memory   synthetic users (demos/agent_memory, a TRAIN split, seed 303+, never dev 101 / test 202), every mention a
           claim with the v2 reliability table measured on that train split, pet totals as sum checks. Worlds whose
           true value was never mentioned are skipped (nothing to learn; the still-current gate handles them).
  shallow  the original uncertain-arithmetic worlds (keeps ordinary requests as they were)
  chain    deep_chain worlds with the reach probe (keeps decide-2's long-chain fix)
Starts from models/api/decide2_liminal.pt. Selection on DEV: memory-dev answer accuracy, shallow accuracy and chain
far-end accuracy, with shallow not allowed to fall more than 0.01 below the start. Output results/memory_train/s<seed>/.
"""
from __future__ import annotations

import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "demos" / "agent_memory"))
import train_deep as TD  # noqa: E402
W, D = TD.W, TD.D
from src.data.uncertain_arith import generate  # noqa: E402
from memory.world import make_users  # noqa: E402
from memory.liminal_layer import ReliabilityTable, build_request  # noqa: E402

KEYS = ["city", "employer", "diet", "car", "dogs", "cats"]
OUT = ROOT / "results" / "memory_train"


def memory_worlds(users, table):
    eng, out = TD._builder(), []
    for u in users:
        req, decode = build_request(u, KEYS, table)
        if not req["claims"]:
            continue
        r = D.DecideRequest(**req)
        qs, order, groups, _ = eng._candidates(r)
        if not order or len(order) > W.G:
            continue
        truth = []
        for q in order:
            want = {v: c for c, v in decode[q].items()}.get(u.final[q], float(u.final[q]) if q in ("dogs", "cats") else None)
            if want is None or want not in [c["value"] for c in groups[q]]:
                truth = None; break
            truth.append(want)
        if truth is None:
            continue
        g = eng._graph(r, order, groups)
        if len(g["nodes"]) > W.N:
            continue
        out.append({"Q": len(order), "graph": g, "slot": list(range(len(g["nodes"]))), "true": truth,
                    "cands": [[c["value"] for c in groups[q]] for q in order]})
    return out


def acc(model, worlds, steps=12):
    """Shallow worlds: exact answer (as in AG). Memory worlds: share of quantities whose top candidate is the truth."""
    if not worlds:
        return 0.0
    model.eval(); model.steps = steps
    if "target" in worlds[0]:
        return W.evaluate(model, worlds)["answer_exact"]
    ok, n = 0, 0
    with torch.no_grad():
        for i in range(0, len(worlds), 64):
            ch = worlds[i:i + 64]
            lg = model(W.collate(ch))
            for k, r in enumerate(ch):
                for q in range(r["Q"]):
                    m = len(r["cands"][q])
                    ok += r["cands"][q][int(lg[k, q, :m].argmax())] == r["true"][q]; n += 1
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--per-epoch", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--reach-weight", type=float, default=1.0)
    ap.add_argument("--time-budget", type=float, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); t0 = time.time()
    run = OUT / f"s{a.seed}"; run.mkdir(parents=True, exist_ok=True)
    if (run / "done").exists():
        print("[done]"); return 0
    cache = OUT / "_sets.pkl"
    if cache.exists():
        sets = pickle.loads(cache.read_bytes())
    else:
        train_users = make_users(3000, seed=303)
        dev_users = make_users(400, seed=101)
        t_train = ReliabilityTable().fit(train_users, KEYS + ["pets_total"], v2=True)
        t_dev = ReliabilityTable().fit(dev_users, KEYS + ["pets_total"], v2=True)
        sets = {"train": memory_worlds(train_users, t_train), "dev": memory_worlds(dev_users, t_dev)}
        cache.write_bytes(pickle.dumps(sets))
    vs = TD.valid_sets()
    torch.manual_seed(a.seed)
    model = TD.build("liminal")
    model.load_state_dict(torch.load(ROOT / "models/api/decide2_liminal.pt", map_location="cpu", weights_only=True))
    model.reach_head = nn.Linear(model.d, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    spe = a.per_epoch // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe, pct_start=0.1)
    st = {"epoch": 0, "batch": 0, "best": -1.0, "log": [], "start": None}
    if (run / "state.pt").exists():
        sv = torch.load(run / "state.pt", weights_only=False)
        model.load_state_dict(sv["model"]); opt.load_state_dict(sv["opt"]); sched.load_state_dict(sv["sched"]); st = sv["st"]
    if st["start"] is None:
        st["start"] = {"memory_dev": acc(model, sets["dev"]), "shallow": acc(model, vs["shallow"]),
                       "chain_far": TD.chain_far_acc(model, vs["chain"])}
        print("start", st["start"], len(sets["train"]), "train memory worlds", len(sets["dev"]), "dev", flush=True)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, run / "state.pt")

    last = time.time()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]
        drng = np.random.default_rng([a.seed, ep])
        n3 = a.per_epoch // 3
        mem = [sets["train"][i] for i in drng.integers(0, len(sets["train"]), n3)]
        shallow = generate(n3, f"mem|{a.seed}|{ep}", (4, 8))
        chains = [TD.chain_world(int(drng.integers(2, 11)), drng, bool(drng.integers(0, 2))) for _ in range(a.per_epoch - 2 * n3)]
        data = mem + shallow + chains
        perm = np.random.default_rng([a.seed, ep, 1]).permutation(len(data)); data = [data[i] for i in perm]
        trng = np.random.default_rng([a.seed, ep, 2, st["batch"]])
        model.train()
        for bi in range(st["batch"], spe):
            batch = data[bi * a.bs:(bi + 1) * a.bs]
            b = W.collate(batch)
            model.steps = int(trng.integers(6, 49))
            lg, states, E0 = TD.forward_states(model, b)
            loss = (F.cross_entropy(lg.view(-1, W.C), b["y"].view(-1), reduction="none") * b["qm"].view(-1)).sum() / b["qm"].sum()
            has_chain = [("H" in r) for r in batch]
            if a.reach_weight > 0 and any(has_chain):
                tg, wt = TD.reach_targets(batch, b, E0, model.steps)
                if wt.sum() > 0:
                    pl = model.reach_head(torch.stack(states)).squeeze(-1)
                    bce = F.binary_cross_entropy_with_logits(pl, tg, reduction="none")
                    wv = wt.unsqueeze(0).expand_as(bce)
                    loss = loss + a.reach_weight * (bce * wv).sum() / wv.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            st["batch"] = bi + 1
            if time.time() - last > 40:
                save(); last = time.time()
            if a.time_budget and time.time() - t0 > a.time_budget:
                save(); print(f"[pause] ep {ep} batch {bi + 1}/{spe}", flush=True); return 3
        m, sh, ch = acc(model, sets["dev"]), acc(model, vs["shallow"]), TD.chain_far_acc(model, vs["chain"])
        ok = sh >= st["start"]["shallow"] - 0.01 and ch >= st["start"]["chain_far"] - 0.02
        score = m if ok else -1.0
        st["log"].append({"epoch": ep, "memory_dev": m, "shallow": sh, "chain_far": ch, "kept_skills": ok})
        if score > st["best"]:
            st["best"] = score
            torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("reach_head")}, run / "best.pt")
        print(f"ep {ep} memory-dev {m:.4f} shallow {sh:.3f} chain-far {ch:.3f} kept {ok}", flush=True)
        st["epoch"] += 1; st["batch"] = 0; save(); last = time.time()
        (run / "log.json").write_text(json.dumps(st, indent=1, default=str))
        if a.time_budget and time.time() - t0 > a.time_budget:
            return 3
    (run / "done").write_text("1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
