"""Pattern 3, audit only: change nothing, just tell the reader which figures have competing sources."""
from _common import decide

claims = [
    {"quantity": "aba_tailors", "value": 20000, "source": "BusinessDay estimate", "source_type": "news"},
    {"quantity": "aba_tailors", "value": 21000, "source": "Stears", "source_type": "news"},
    {"quantity": "aba_tailors", "value": 50000, "source": "association president, quoted", "source_type": "industry"},
    {"quantity": "abuja_shortlets", "value": 913, "source": "AirDNA (Aug)", "source_type": "research"},
    {"quantity": "abuja_shortlets", "value": 1032, "source": "AirDNA (Oct)", "source_type": "research"},
]
for d in decide({"claims": claims, "quantities": [{"id": "aba_tailors", "tolerance": 0.06},
                                                   {"id": "abuja_shortlets", "tolerance": 0.15}]})["decisions"]:
    flag = "OK" if d["trust"] == "trust" else "VERIFY"
    print(f"[{flag}] {d['quantity']}: {d['value']:,.0f}  candidates "
          + ", ".join(f"{c['value']:,.0f} ({c['probability']:.0%})" for c in d["candidates"]))
