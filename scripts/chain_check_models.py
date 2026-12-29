"""Long-chain check of the served decide models (SUMMARY BN): far-end accuracy on cross-checked chains, 6 random chains per length."""
import sys, random; sys.path.insert(0, ".")
import liminal_api.decide as D
def chain(H, seed):
    r = random.Random(seed); vals = [r.randint(300, 900) for _ in range(H + 1)]; delta = r.choice([40, 90, 130])
    claims = [{"quantity": "q0", "value": vals[0], "source": f"official {i}", "reliability": 0.9} for i in range(3)]
    for k in range(1, H + 1):
        pair = [(vals[k], "a"), (vals[k] + delta * r.choice([1, -1]), "b")]; r.shuffle(pair)
        claims += [{"quantity": f"q{k}", "value": v, "source": s, "reliability": 0.59} for v, s in pair]
    checks = [{"kind": "diff", "quantities": [f"q{k}", f"q{k + 1}"], "value": vals[k] - vals[k + 1], "tolerance": 0.0005,
               "source": "ledger", "reliability": 0.9} for k in range(H)]
    return D.DecideRequest(quantities=[{"id": f"q{k}", "tolerance": 0.0005} for k in range(H + 1)], claims=claims, checks=checks), vals
E = {"decide": D.Engine("models/api/decide_liminal.pt"),
     "decide-2": D.Engine("models/api/decide2_liminal.pt", slots=160, quantities=48, max_factors=400, steps=(12, 3, 160), fit_batch=True),
     "decide-many": D.Engine("models/api/decide_many_liminal.pt", features="v2", fit_batch=True)}
for H in (2, 4, 8, 12, 16, 24, 32):
    row = []
    for name, e in E.items():
        far = allk = cw = n = 0
        for s in range(6):
            req, vals = chain(H, 1000 * H + s)
            try: dec = {d["quantity"]: d for d in e.decide(req)["decisions"]}
            except Exception as ex: row.append(f"{name}: refused ({str(ex)[:40]})"); break
            ok = [abs(dec[f"q{k}"]["value"] - vals[k]) < 1e-6 for k in range(H + 1)]
            far += ok[-1]; allk += sum(ok) / len(ok); n += 1
            cw += sum(1 for k in range(H + 1) if dec[f"q{k}"]["trust"] == "trust" and not ok[k])
        else:
            row.append(f"{name}: far {far}/{n}, all {allk / n:.2f}, trusted-wrong {cw}")
    print(f"H={H:2d} | " + " | ".join(row), flush=True)
