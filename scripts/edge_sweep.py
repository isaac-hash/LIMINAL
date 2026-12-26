"""Edge-case sweep of the LIMINAL API over HTTP (TestClient). Prints status and a short reason per case.
A 5xx, a crash, or a 200 with NaN/inf in it is a bug; 4xx with a clear message is the expected answer to bad input."""
import json, math, sys
from fastapi.testclient import TestClient
from liminal_api.app import app

C = TestClient(app, raise_server_exceptions=False)
Q = lambda v, s="official", q="x": {"quantity": q, "value": v, "source": s, "source_type": s}


def call(payload, model="liminal/decide", raw=None, **body):
    b = raw if raw is not None else {"model": model, "messages": [{"role": "user", "content": payload if isinstance(payload, str) else json.dumps(payload, allow_nan=True)}], **body}
    r = C.post("/v1/chat/completions", content=b if isinstance(b, (str, bytes)) else json.dumps(b, allow_nan=True),
               headers={"content-type": "application/json"})
    return r


CASES = {
    "nan value": {"claims": [Q(float("nan")), Q(5)]},
    "inf value": {"claims": [Q(float("inf")), Q(5)]},
    "zero values": {"claims": [Q(0), Q(0, "news"), Q(3, "blog")]},
    "negative values": {"claims": [Q(-5), Q(-5, "news"), Q(5, "blog")]},
    "huge values": {"claims": [Q(1e300), Q(1e300, "news"), Q(2e300, "blog")]},
    "tiny values": {"claims": [Q(1e-12), Q(1.01e-12, "news"), Q(5e-12, "blog")]},
    "one claim": {"claims": [Q(7)]},
    "tolerance 0": {"quantities": [{"id": "x", "tolerance": 0}], "claims": [Q(1), Q(1.0000001, "news")]},
    "claim for undeclared quantity": {"quantities": [{"id": "x"}], "claims": [Q(1), Q(2, q="y")]},
    "duplicate quantity ids": {"quantities": [{"id": "x"}, {"id": "x"}], "claims": [Q(1)]},
    "check on unknown quantity": {"claims": [Q(1), Q(2, q="y")], "checks": [{"kind": "sum", "quantities": ["x", "z"], "value": 3}]},
    "check zero value": {"claims": [Q(1), Q(-1, q="y")], "checks": [{"kind": "sum", "quantities": ["x", "y"], "value": 0}]},
    "product with zero": {"claims": [Q(0), Q(5, q="y")], "checks": [{"kind": "product", "quantities": ["x", "y"], "value": 0}]},
    "diff with 3 quantities": {"claims": [Q(1), Q(2, q="y"), Q(3, q="z")], "checks": [{"kind": "diff", "quantities": ["x", "y", "z"], "value": 1}]},
    "check same quantity twice": {"claims": [Q(2)], "checks": [{"kind": "sum", "quantities": ["x", "x"], "value": 4}]},
    "nan in check": {"claims": [Q(1), Q(2, q="y")], "checks": [{"kind": "sum", "quantities": ["x", "y"], "value": float("nan")}]},
    "bound min>max": {"claims": [Q(5)], "bounds": [{"quantity": "x", "min": 10, "max": 1}]},
    "bound unknown quantity": {"claims": [Q(5)], "bounds": [{"quantity": "zz", "max": 1}]},
    "bound excludes all, quantity in a check": {"claims": [Q(50), Q(2, q="y")], "bounds": [{"quantity": "x", "max": 10, "source_type": "official"}],
                                              "checks": [{"kind": "sum", "quantities": ["x", "y"], "value": 52}]},
    "scope excludes all, quantity in a check": {"quantities": [{"id": "x", "scope": {"place": "lagos"}}, {"id": "y"}],
                                               "claims": [{**Q(50), "scope": {"place": "kano"}}, Q(2, q="y")],
                                               "checks": [{"kind": "sum", "quantities": ["x", "y"], "value": 52}]},
    "nested scope value": {"quantities": [{"id": "x", "scope": {"place": {"a": [1, {"b": 2}]}}}], "claims": [{**Q(1), "scope": {"place": [1, 2]}}]},
    "scope range with text": {"quantities": [{"id": "x", "scope": {"year": {"min": 2020}}}], "claims": [{**Q(1), "scope": {"year": "recent"}}]},
    "garbage as_of": {"quantities": [{"id": "x", "prefer_recent": True}], "claims": [{**Q(1), "as_of": "yesterday"}, {**Q(2), "as_of": "2024-13"}]},
    "unknown source_type": {"claims": [Q(1, "wizard"), Q(2, "news")]},
    "many distinct values one quantity": {"claims": [Q(float(i), "news") for i in range(1, 400)]},
    "many quantities": {"claims": [Q(float(i), "news", q=f"q{i}") for i in range(600)]},
    "2000 claims": {"claims": [Q(float(i % 3 + 1), "news", q=f"q{i % 50}") for i in range(2000)]},
    "deep chain 60": {"claims": [Q(1.0, "news", q=f"c{i}") for i in range(61)],
                      "checks": [{"kind": "diff", "quantities": [f"c{i+1}", f"c{i}"], "value": 0} for i in range(60)]},
    "empty claims": {"claims": []},
    "no claims key": {"quantities": [{"id": "x"}]},
    "value as string number": {"claims": [{**Q(1), "value": "12"}]},
    "value with comma": {"claims": [{**Q(1), "value": "1,200"}]},
    "extra unknown fields": {"claims": [{**Q(1), "colour": "red"}], "wat": 1},
}
RAW = {
    "body is a list": "[1,2]",
    "body not json": "hello",
    "messages missing": json.dumps({"model": "liminal/decide"}),
    "messages not a list": json.dumps({"model": "liminal/decide", "messages": "hi"}),
    "content as parts": json.dumps({"model": "liminal/decide", "messages": [{"role": "user", "content": [{"type": "text", "text": json.dumps({"claims": [Q(1)]})}]}]}),
    "content plain prose": json.dumps({"model": "liminal/decide", "messages": [{"role": "user", "content": "what is 2+2"}]}),
    "content json list": json.dumps({"model": "liminal/decide", "messages": [{"role": "user", "content": "[1,2]"}]}),
    "model missing": json.dumps({"messages": [{"role": "user", "content": "{}"}]}),
    "stream on": json.dumps({"model": "liminal/decide", "stream": True, "messages": [{"role": "user", "content": json.dumps({"claims": [Q(1)]})}]}),
    "documents empty": json.dumps({"model": "liminal/documents", "messages": [{"role": "user", "content": json.dumps({"question": "q", "documents": []})}]}),
}

bad = 0
for name, p in list(CASES.items()) + [(k, None) for k in RAW]:
    for model in (["liminal/decide", "liminal/decide-2"] if p is not None else ["-"]):
        r = call(p, model=model) if p is not None else call(None, raw=RAW[name])
        txt = r.text
        try:
            js = r.json()
        except Exception:
            js = None
        flag = ""
        if r.status_code >= 500: flag = "BUG 5xx"
        elif r.status_code == 200 and re.search(r"\bNaN\b|Infinity", txt) if (re := __import__("re")) else False: flag = "BUG nan in 200"
        if flag: bad += 1
        msg = (js or {}).get("error", {}).get("message") if isinstance(js, dict) and "error" in js else ""
        dec = ""
        if r.status_code == 200 and isinstance(js, dict) and "liminal" in js:
            ds = js["liminal"].get("decisions", [])
            dec = f"{len(ds)} decisions; first {ds[0]['quantity']}={ds[0]['value']} {ds[0]['trust']}" if ds else "0 decisions"
        print(f"{flag:15s} {r.status_code} {model:16s} {name}: {(msg or dec or txt[:100])[:150]}")
print("bugs:", bad)
