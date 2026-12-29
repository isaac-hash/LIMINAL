"""Fraud test A, trained-scorer arm. grayson-1 could not separate BAF fraud on dev even with true values and field
meanings (AUC 0.44 / 0.43; SUMMARY BE), so the state-cleaning question is asked of what banks use: a fraud model
trained on their own history. HistGradientBoosting on months 0-5 (true values, dev sample rows left out); scored on
the same dev (300) / test (800, months 6-7) samples and versions as fraud_state_test.py. Test scored once per condition.
Review-queue metric: share of fraud vs genuine applications with any field LIMINAL marks CHECK, vs any field whose
sources disagree."""
import json, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fraud_state_test as F
CAT = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
split, cond = sys.argv[1], sys.argv[2]
out = F.OUT / (f"model_final_test_{cond}.json" if split == "test" else f"model_dev_{cond}.json")
if split == "test" and out.exists():
    sys.exit(f"already scored once: {out}")
t0 = time.time()
df = pd.read_csv(F.ROOT / "data" / "baf" / "Base.csv")
cats = {c: sorted(df[c].astype(str).unique()) for c in CAT}
def enc(frame):
    X = frame.drop(columns=["fraud_bool", "month"]).copy()
    for c in CAT:
        X[c] = X[c].astype(str).map({v: i for i, v in enumerate(cats[c])}).astype(float)
    return X.astype(float)
dev_rows = F.sample("dev", 75, 225)
train = df[df.month <= 5]
# leave the dev sample out of training (match on every column)
key = lambda r: tuple(str(r[c]) for c in df.columns)
dev_keys = {key(r) for r in dev_rows}
train = train[[key(r) not in dev_keys for r in train.astype(str).to_dict("records")]] if len(dev_keys) else train
X, y = enc(train), train.fraud_bool.values
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, categorical_features=[X.columns.get_loc(c) for c in CAT],
                                     class_weight="balanced", random_state=0).fit(X, y)
print(f"trained on {len(train)} rows ({y.sum()} fraud) in {time.time()-t0:.0f}s")
rows = dev_rows if split == "dev" else F.sample("test", 200, 600)
from liminal_api import decide as D
engine = D.Engine(F.ROOT / "models" / "api" / "decide_liminal.pt")
versions = ["true", "applicant", "majority", "liminal"]
frames = {v: [] for v in versions}; check_any, disagree_any, yy = [], [], []
for i, row in enumerate(rows):
    rng = random.Random(f"{cond}|{split}|{i}")
    rep = F.reports(row, cond, rng); lim = F.liminal_resolve(rep, engine, D, cond)
    for v in versions:
        st = F.state_for(row, v, rep, lim); st["fraud_bool"] = row["fraud_bool"]; st["month"] = row["month"]
        frames[v].append(st)
    check_any.append(any(lim[f][1] != "trust" for f in rep)); disagree_any.append(any(len({x for _, x in reps}) > 1 for _, reps in rep.values()))
    yy.append(int(row["fraud_bool"]))
yy = np.array(yy); res = {"split": split, "cond": cond, "n": len(rows), "fraud": int(yy.sum()), "scorer": {}}
for v in versions:
    fr = pd.DataFrame(frames[v])[df.columns]
    for c in df.columns:
        if c not in CAT: fr[c] = pd.to_numeric(fr[c])
    p = clf.predict_proba(enc(fr))[:, 1]
    pos, neg = list(p[yy == 1]), list(p[yy == 0])
    res["scorer"][v] = {"auc": round(F.auc(pos, neg), 4), "recall_at_5pct_fpr": round(F.recall_at_fpr(pos, neg), 4)}
ca, da = np.array(check_any), np.array(disagree_any)
res["review_queue"] = {"liminal_any_check": {"fraud": round(ca[yy == 1].mean(), 4), "genuine": round(ca[yy == 0].mean(), 4)},
                       "any_disagreement": {"fraud": round(da[yy == 1].mean(), 4), "genuine": round(da[yy == 0].mean(), 4)}}
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print(f"{time.time()-t0:.0f}s")
