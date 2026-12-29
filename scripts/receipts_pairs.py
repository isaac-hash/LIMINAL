"""Receipts pipeline with fewer agents (SUMMARY BK): every pair and every trio of the five agents.
With two agents a vote cannot settle a 1-1 disagreement; the receipt's own arithmetic can. Same dev-fitted
reliabilities as receipts_eval.py; test scored once. -> results/receipts/pairs.json"""
import itertools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import receipts_eval as E, receipts_collect as R
import liminal_api.decide as D

ALL = list(R.AGENTS); F = R.FIELDS


def main():
    rows = E.load(); dev = [r for r in rows if r["split"] == "dev"]; test = [r for r in rows if r["split"] == "test"]
    rel = {m: {f: (sum(E.val(r["ex"][m], f) == r["gold"][f] for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 1) /
               (sum(1 for r in dev if f in r["gold"] and E.val(r["ex"][m], f) is not None) + 2) for f in F} for m in ALL}
    full = {m: sum(all(E.val(r["ex"][m], f) == v for f, v in r["gold"].items()) for r in dev) for m in ALL}
    eng = D.Engine(ROOT / "models" / "api" / "decide_liminal.pt", fit_batch=True)
    out = {}
    for k in (1, 2, 3):
        res = []
        for team in itertools.combinations(ALL, k):
            R.AGENTS = list(team); best = max(team, key=lambda m: full[m]); P, A = {}, {}
            for r in test:
                rid = r["id"]
                P.setdefault("weighted", {})[rid] = {f: E.vote(r, f, team, rel, True, best) for f in F}
                good = [m for m in team if E.adds_up(r["ex"][m])]
                cv = {f: E.vote(r, f, good or team, rel, True, best) for f in F}
                P.setdefault("consistent_vote", {})[rid] = cv
                A.setdefault("agree", {})[rid] = all(len({E.val(r["ex"][m], f) for m in team}) == 1 for f in F) and r["ex"][best] is not None
                A.setdefault("agree_and_adds_up", {})[rid] = A["agree"][rid] and E.adds_up(r["ex"][best])
                A.setdefault("consistent_vote", {})[rid] = E.adds_up(cv)
                for checks in (False, True):
                    kk = "liminal_checks" if checks else "liminal_claims"
                    p, t = E.run_liminal(r, eng, rel, {}, checks)
                    P.setdefault(kk, {})[rid] = p; A.setdefault(kk, {})[rid] = bool(t) and all(v == "trust" for v in t.values())
            res.append({"team": [m.split("/")[-1] for m in team],
                        "pick": {a: E.score(test, P[a])["receipt_all_correct"] for a in P},
                        "gate": {"agree": E.gate(test, P["weighted"], A["agree"]),
                                 "agree_and_adds_up": E.gate(test, P["weighted"], A["agree_and_adds_up"]),
                                 "consistent_vote_adds_up": E.gate(test, P["consistent_vote"], A["consistent_vote"]),
                                 "liminal_claims_trust": E.gate(test, P["liminal_claims"], A["liminal_claims"]),
                                 "liminal_checks_trust": E.gate(test, P["liminal_checks"], A["liminal_checks"])}})
        mean = lambda xs: round(sum(xs) / len(xs), 4)
        out[f"{k}_agents"] = {"teams": res,
            "mean_pick": {a: mean([t["pick"][a] for t in res]) for a in res[0]["pick"]},
            "mean_gate": {g: {"auto_accepted": mean([t["gate"][g]["auto_accepted"] for t in res]),
                              "wrong_per_1k_receipts": round(1000 * sum(t["gate"][g]["wrong_among_accepted"] for t in res) / (len(res) * len(test)), 2),
                              "precision": mean([t["gate"][g]["precision"] for t in res])} for g in res[0]["gate"]}}
    R.AGENTS = ALL
    (E.OUT / "pairs.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items(): print(k, json.dumps(v["mean_pick"]), "\n ", json.dumps(v["mean_gate"]))


if __name__ == "__main__":
    main()
