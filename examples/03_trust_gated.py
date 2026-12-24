"""Pattern 2, trust-gated decide: only replace your current figure when LIMINAL says "trust", never replace a
figure the user owns (their own price, their brief). Otherwise keep it and show the rivals for the user to verify."""
from _common import decide


def cross_check(current: float, user_owned: bool, claims: list[dict]) -> dict:
    d = decide({"claims": claims})["decisions"][0]
    if d["value"] == current:
        return {"value": current, "status": "sources agree" if d["trust"] == "trust" else "verify"}
    if user_owned:
        return {"value": current, "status": "kept: user's own figure", "sources_lean_to": d["value"]}
    if d["trust"] != "trust":
        return {"value": current, "status": "verify", "sources_lean_to": d["value"],
                "others": [c["value"] for c in d["candidates"]]}
    return {"value": d["value"], "status": "replaced", "was": current}


claims = [{"quantity": "pharmacies_abuja", "value": 1084, "source": "Pharmacy Council (court filing)", "source_type": "regulator"},
          {"quantity": "pharmacies_abuja", "value": 1090, "source": "PSN FCT chapter", "source_type": "industry"},
          {"quantity": "pharmacies_abuja", "value": 193, "source": "one enforcement sweep in AMAC", "source_type": "news"}]
print(cross_check(193, user_owned=False, claims=claims))
print(cross_check(193, user_owned=True, claims=claims))
