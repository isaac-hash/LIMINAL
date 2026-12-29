"""Fraud test B: the LIMINAL architecture as a fraud detector on the Elliptic Bitcoin transaction graph.

Data: Elliptic (Weber et al. 2019): 203,769 transactions, 234,355 edges, 49 timesteps; 4,545 illicit / 42,019 licit /
157,205 unlabelled; 165 features (first 93 'local', rest aggregated). data/elliptic/elliptic.npz (from the HF mirror
yhoma/elliptic-bitcoin-dataset; counts match the paper).
Split (standard temporal): train t1-27, validation t28-34 (early stopping + decision threshold), test t35-49 (scored
once per config). Metric: illicit-class F1 (the benchmark's standard), precision, recall, ROC AUC.
Models (hidden 64; all neural ones full-batch, undirected edges, unlabelled nodes take part in message passing):
  liminal - LIMINAL's reasoning step on a sparse graph: input MLP, then T steps of the SAME weights: message
            MLP phi(h_i, h_j), edge gate sigma(g(h_i, h_j)), max aggregation, GRUCell update; readout on [h_T, h_0]
  gcn, gat (4 heads), gin (sum, MLP) - 2 layers each;  mlp - features only;  rf - random forest, features only
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "elliptic"; OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() - 1))


def load(feats):
    d = np.load(ROOT / "data" / "elliptic" / "elliptic.npz", mmap_mode="r")
    X = d["X"] if feats == "all" else d["X"][:, :93]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    src, dst = d["src"], d["dst"]
    ei = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], 1)      # undirected
    return (torch.tensor(X, dtype=torch.float32), torch.tensor(d["y"].astype(np.int64)), torch.tensor(d["ts"]),
            torch.tensor(ei, dtype=torch.long))


def by_timestep(X, y, ts, ei):
    """Each timestep is its own connected piece of the graph (every edge stays inside one timestep), so message
    passing per timestep is exactly full-graph message passing, at a fraction of the memory."""
    out = {}
    for t in range(1, 50):
        nodes = torch.nonzero(ts == t).squeeze(1)
        remap = torch.full((X.shape[0],), -1, dtype=torch.long); remap[nodes] = torch.arange(len(nodes))
        keep = (remap[ei[0]] >= 0)
        out[t] = (X[nodes], y[nodes], torch.stack([remap[ei[0][keep]], remap[ei[1][keep]]]))
    return out


def masks(y, ts):
    lab = y >= 0
    return lab & (ts <= 27), lab & (ts >= 28) & (ts <= 34), lab & (ts >= 35)


def seg_max(msg, idx, n):
    out = torch.full((n, msg.shape[1]), float("-inf"))
    out = out.scatter_reduce(0, idx.unsqueeze(1).expand_as(msg), msg, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


def seg_sum(msg, idx, n):
    return torch.zeros(n, msg.shape[1]).index_add_(0, idx, msg)


class Liminal(nn.Module):
    def __init__(self, d_in, h=64, steps=3, agg="max"):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h))
        self.phi = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, h))
        self.gate = nn.Linear(2 * h, 1)
        self.gru = nn.GRUCell(h, h)
        self.out = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 2))
        self.steps, self.agg = steps, agg

    def forward(self, x, ei):
        n = x.shape[0]; s, t = ei
        h0 = self.inp(x); h = h0
        for _ in range(self.steps):                                   # the same weights at every step
            pair = torch.cat([h[t], h[s]], 1)
            m = self.phi(pair) * torch.sigmoid(self.gate(pair))
            a = seg_max(m, t, n) if self.agg == "max" else seg_sum(m, t, n)
            h = self.gru(a, h)
        return self.out(torch.cat([h, h0], 1))


class GCN(nn.Module):
    def __init__(self, d_in, h=64):
        super().__init__(); self.l1, self.l2, self.o = nn.Linear(d_in, h), nn.Linear(h, h), nn.Linear(h, 2)
    def prop(self, x, ei, norm):
        s, t = ei; n = x.shape[0]
        return seg_sum(x[s] * norm.unsqueeze(1), t, n) + x / (self.deg + 1)
    def forward(self, x, ei):
        n = x.shape[0]; s, t = ei
        self.deg = torch.zeros(n).index_add_(0, t, torch.ones(t.shape[0])).unsqueeze(1)
        d = (self.deg.squeeze(1) + 1).rsqrt(); norm = d[s] * d[t]
        h = Fn.relu(self.prop(self.l1(x), ei, norm)); h = Fn.relu(self.prop(self.l2(h), ei, norm))
        return self.o(h)


class GAT(nn.Module):
    def __init__(self, d_in, h=64, heads=4):
        super().__init__(); self.heads, self.dh = heads, h // heads
        self.w1, self.w2 = nn.Linear(d_in, h, bias=False), nn.Linear(h, h, bias=False)
        self.a1, self.a2 = nn.Parameter(torch.randn(2, heads, self.dh) * 0.1), nn.Parameter(torch.randn(2, heads, self.dh) * 0.1)
        self.o = nn.Linear(h, 2)
    def layer(self, x, ei, w, a):
        n = x.shape[0]; s, t = ei
        sl = torch.arange(n); s = torch.cat([s, sl]); t = torch.cat([t, sl])        # self-loops
        z = w(x).view(n, self.heads, self.dh)
        e = Fn.leaky_relu((z[t] * a[0]).sum(-1) + (z[s] * a[1]).sum(-1), 0.2)          # [E, heads]
        emax = torch.full((n, self.heads), float("-inf")).scatter_reduce(0, t.unsqueeze(1).expand_as(e), e, "amax")
        ex = torch.exp(e - emax[t]); den = torch.zeros(n, self.heads).index_add_(0, t, ex)
        alpha = ex / (den[t] + 1e-16)
        out = torch.zeros(n, self.heads, self.dh).index_add_(0, t, z[s] * alpha.unsqueeze(-1))
        return out.reshape(n, -1)
    def forward(self, x, ei):
        h = Fn.elu(self.layer(x, ei, self.w1, self.a1)); h = Fn.elu(self.layer(h, ei, self.w2, self.a2))
        return self.o(h)


class GIN(nn.Module):
    def __init__(self, d_in, h=64):
        super().__init__()
        self.m1 = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h))
        self.m2 = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.eps = nn.Parameter(torch.zeros(2)); self.o = nn.Linear(h, 2)
    def forward(self, x, ei):
        n = x.shape[0]; s, t = ei
        h = Fn.relu(self.m1((1 + self.eps[0]) * x + seg_sum(x[s], t, n)))
        h = Fn.relu(self.m2((1 + self.eps[1]) * h + seg_sum(h[s], t, n)))
        return self.o(h)


class MLP(nn.Module):
    def __init__(self, d_in, h=64):
        super().__init__(); self.n = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
    def forward(self, x, ei):
        return self.n(x)


# hidden sizes chosen so every neural model has ~60k parameters (LIMINAL at h=64 has 60.7k with all features)
HIDDEN = {"liminal": 64, "gcn": 176, "gat": 176, "gin": 116, "mlp": 176}


def make(name, d_in, steps=3):
    h = HIDDEN[name]
    return Liminal(d_in, h=h, steps=steps) if name == "liminal" else {"gcn": GCN, "gat": GAT, "gin": GIN, "mlp": MLP}[name](d_in, h)


def metrics(p, y, thr):
    pred = p >= thr; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn); f1 = 2 * prec * rec / max(1e-9, prec + rec)
    order = np.argsort(p); r = np.empty(len(p)); r[order] = np.arange(1, len(p) + 1)
    npos, nneg = (y == 1).sum(), (y == 0).sum(); aucv = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    return {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4), "auc": round(float(aucv), 4)}


def best_thr(p, y):
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 300)))
    return float(max(grid, key=lambda t: metrics(p, y, t)["f1"]))


def run(model_name, feats, seed, epochs, budget, steps):
    tag = f"{model_name}{'' if model_name != 'liminal' else f'_T{steps}'}_{feats}_s{seed}"
    done = OUT / f"{tag}.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time(); X, y, ts, ei = load(feats); tr, va, te = masks(y, ts)
    yn = y.numpy()
    if model_name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=100, max_features=50, n_jobs=-1, random_state=seed, class_weight=None)
        rf.fit(X[tr | va].numpy(), yn[(tr | va).numpy()])                 # RF has nothing to stop early: train t1-34
        pv = rf.predict_proba(X[va].numpy())[:, 1]; pt = rf.predict_proba(X[te].numpy())[:, 1]
        res = {"tag": tag, "params": None, "threshold": 0.5, "val": metrics(pv, yn[va.numpy()], 0.5),
               "test": metrics(pt, yn[te.numpy()], 0.5), "seconds": round(time.time() - t0)}
        done.write_text(json.dumps(res, indent=1)); return res
    torch.manual_seed(seed); np.random.seed(seed)
    G = by_timestep(X, y, ts, ei); del X
    TR, VA, TE = range(1, 28), range(28, 35), range(35, 50)
    M = make(model_name, G[1][0].shape[1], steps)
    opt = torch.optim.Adam(M.parameters(), lr=3e-3, weight_decay=5e-4)
    ytr = torch.cat([G[t][1] for t in TR]); wpos = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, wpos ** 0.5]), ignore_index=-1)

    def predict(steps_):
        M.eval(); ps, ys, tt = [], [], []
        with torch.no_grad():
            for t in steps_:
                x, yy, e = G[t]; keep = yy >= 0
                ps.append(torch.softmax(M(x, e), 1)[keep, 1]); ys.append(yy[keep]); tt.append(torch.full((int(keep.sum()),), t))
        return torch.cat(ps).numpy(), torch.cat(ys).numpy(), torch.cat(tt).numpy()

    ck = OUT / f"{tag}.ckpt"; st = {"epoch": 0, "best": -1, "best_state": None, "bad": 0}
    if ck.exists():
        st = torch.load(ck, weights_only=False); M.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    rng = np.random.default_rng(seed + st["epoch"])
    while st["epoch"] < epochs and st["bad"] < 30:
        M.train()
        for t in rng.permutation(list(TR)):                        # one optimiser step per training timestep
            x, yy, e = G[int(t)]; opt.zero_grad(); loss = lossf(M(x, e), yy); loss.backward(); opt.step()
        st["epoch"] += 1
        if st["epoch"] % 5 == 0:
            pv, yv, _ = predict(VA); f = metrics(pv, yv, best_thr(pv, yv))["f1"]
            if f > st["best"]:
                st.update(best=f, bad=0, best_state={k: v.clone() for k, v in M.state_dict().items()})
            else:
                st["bad"] += 5
        if time.time() - t0 > budget:
            st["model"], st["opt"] = M.state_dict(), opt.state_dict(); torch.save(st, ck)
            return {"tag": tag, "paused_at_epoch": st["epoch"], "best_val_f1": st["best"]}
    M.load_state_dict(st["best_state"])
    pv, yv, _ = predict(VA); thr = best_thr(pv, yv); pt, yt, tt = predict(TE)
    res = {"tag": tag, "params": sum(q.numel() for q in M.parameters()), "epochs": st["epoch"], "threshold": round(thr, 4),
           "val": metrics(pv, yv, thr), "test": metrics(pt, yt, thr),
           "test_by_timestep": {int(t): metrics(pt[tt == t], yt[tt == t], thr)["f1"] for t in TE if (yt[tt == t] == 1).any()},
           "seconds": round(time.time() - t0)}
    done.write_text(json.dumps(res, indent=1))
    if ck.exists(): ck.rename(ck.with_suffix(".ckpt.done"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--feats", default="all")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--budget", type=float, default=150); ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args(); r = run(a.model, a.feats, a.seed, a.epochs, a.budget, a.steps)
    print(json.dumps({k: r[k] for k in r if k != "test_by_timestep"}))
