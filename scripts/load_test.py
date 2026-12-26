"""Latency under concurrent load, in-process over HTTP (TestClient). Typical requests: an AP order (3 claims x 4 qty +
2 product checks), a market sizing (4 qty, 6 claims, 1 product check), a 10-link chain on decide-2."""
import json, statistics as st, sys, threading, time
from fastapi.testclient import TestClient
from liminal_api.app import app

C = TestClient(app)
Q = lambda q, v, s: {"quantity": q, "value": v, "source_type": s}
AP = {"claims": [Q("qty", 100, "invoice"), Q("qty", 100, "official"), Q("qty", 98, "company"), Q("price", 5000, "invoice"),
                 Q("price", 5000, "official"), Q("total", 500000, "invoice"), Q("total", 490000, "company")],
      "checks": [{"kind": "product", "quantities": ["qty", "price"], "value": 500000, "source_type": "invoice"}]}
MKT = {"claims": [Q("n", 3329156, "official"), Q("n", 11000000, "blog"), Q("p", 0.5, "assumed"), Q("s", 300000, "assumed"),
                  Q("n", 3300000, "news"), Q("p", 0.45, "survey")],
       "checks": [{"kind": "product", "quantities": ["n", "p", "s"], "value": 499e9, "source_type": "research"}]}
CHAIN = {"claims": [Q(f"c{i}", 1.0, "news") for i in range(11)],
         "checks": [{"kind": "diff", "quantities": [f"c{i+1}", f"c{i}"], "value": 0} for i in range(10)]}
CASES = [("AP order", "liminal/decide", AP), ("market sizing", "liminal/decide", MKT), ("10-link chain", "liminal/decide-2", CHAIN)]


def run(model, p, n, conc):
    lat, errs, lock = [], [0], threading.Lock()
    body = {"model": model, "messages": [{"role": "user", "content": json.dumps(p)}]}
    def worker(k):
        for _ in range(k):
            t = time.perf_counter(); r = C.post("/v1/chat/completions", json=body); d = time.perf_counter() - t
            with lock:
                lat.append(d * 1000); errs[0] += r.status_code != 200
    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(n // conc,)) for _ in range(conc)]
    [t.start() for t in ts]; [t.join() for t in ts]
    wall = time.perf_counter() - t0
    lat.sort()
    return {"n": len(lat), "conc": conc, "p50_ms": round(st.median(lat), 1), "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 1),
            "rps": round(len(lat) / wall, 1), "errors": errs[0]}


for name, model, p in CASES:
    for conc in (1, 8):
        print(name, model, json.dumps(run(model, p, 80 if conc > 1 else 40, conc)), flush=True)
