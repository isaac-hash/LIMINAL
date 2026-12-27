"""LIMINAL as an add-on to agent memory.

Instead of letting the newest fact overwrite the old one, the store keeps every mention and, when the agent needs a
fact, sends all mentions of it to LIMINAL as claims:
  - each mention's reliability comes from a table MEASURED on past chats (here: the dev split), keyed by how it was
    phrased, whether a later firm statement contradicts it, and how old it is;
  - mentions of a total ("my three pets") become cross-checks on the parts (dogs + cats).
LIMINAL picks the value to believe and labels it `trust` (use it) or `check` (ask the user before relying on it).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from .standard import FIRM_SHOWN, visible

REPO = Path(__file__).resolve().parents[3]
PARTS = {"pets_total": ["dogs", "cats"]}
_engine = None


def engine():
    global _engine
    if _engine is None:
        sys.path.insert(0, str(REPO))
        from liminal_api import decide as D
        _engine = (D, D.Engine(REPO / "models" / "api" / "decide_liminal.pt"))
    return _engine


def age_bucket(session, n_sessions):
    age = n_sessions - 1 - session
    return "recent" if age < 5 else ("mid" if age < 15 else "old")


def features(vis, n_sessions):
    """One feature tuple per visible mention: (phrasing, superseded by a later firm statement, age)."""
    out = []
    for v in vis:
        sup = any(w["session"] > v["session"] and w["shown"] in FIRM_SHOWN and w["value"] != v["value"] for w in vis)
        out.append((v["shown"], sup, age_bucket(v["session"], n_sessions)))
    return out


class ReliabilityTable:
    """P(a mention's value is the CURRENT value | phrasing, superseded, age), measured on past users."""

    def __init__(self, prior=(1.0, 1.0)):
        self.hits, self.n, self.prior = defaultdict(float), defaultdict(float), prior

    def fit(self, users, keys):
        for u in users:
            for key in keys:
                vis = visible(u.mentions, key)
                for v, f in zip(vis, features(vis, u.sessions)):
                    if key in PARTS:                  # totals are scored as checks, in their own rows
                        f = ("total_" + f[0],) + f[1:]
                    self.n[f] += 1
                    self.hits[f] += v["value"] == u.final[key]
        return self

    def __call__(self, f):
        a, b = self.prior
        if self.n.get(f):
            r = (self.hits[f] + a) / (self.n[f] + a + b)
        else:                                       # back off: same phrasing and superseded flag, any age
            hs = sum(self.hits[g] for g in self.n if g[:2] == f[:2]); ns = sum(self.n[g] for g in self.n if g[:2] == f[:2])
            r = (hs + a) / (ns + a + b)
        return min(max(r, 0.05), 0.95)

    def rows(self):
        return sorted(((f, int(self.n[f]), self.hits[f] / self.n[f]) for f in self.n), key=lambda x: (-x[1]))


def _code(value, codes):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    codes.setdefault(value, float(len(codes) + 1))
    return codes[value]


def build_request(user, keys, table: ReliabilityTable):
    """Every mention of `keys` becomes a claim; totals of parts in `keys` become sum checks."""
    claims, checks, decode = [], [], {}
    for key in keys:
        codes = {}
        vis = visible(user.mentions, key)
        for v, f in zip(vis, features(vis, user.sessions)):
            claims.append({"quantity": key, "value": _code(v["value"], codes), "reliability": table(f),
                           "source": f"{f[0]} (session {v['session']})", "evidence_id": f"m{v['i']}"})
        decode[key] = {c: val for val, c in codes.items()}
    for total, parts in PARTS.items():
        if all(p in keys for p in parts):
            vis = visible(user.mentions, total)
            for v, f in zip(vis, features(vis, user.sessions)):
                checks.append({"kind": "sum", "quantities": parts, "value": float(v["value"]), "tolerance": 0.0,
                               "reliability": table(("total_" + f[0],) + f[1:]),
                               "source": f"total, {f[0]} (session {v['session']})"})
    return {"claims": claims, "checks": checks}, decode


def decide(user, keys, table: ReliabilityTable):
    """Returns {key: {"value", "trust", "confidence", "vote_value"}} for keys that have at least one mention."""
    D, E = engine()
    req, decode = build_request(user, keys, table)
    if not req["claims"]:
        return {}
    out = E.decide(D.DecideRequest(**req))
    res = {}
    for d in out["decisions"]:
        key = d["quantity"]
        dec = lambda x: decode[key].get(x, int(x) if float(x).is_integer() else x)
        res[key] = {"value": dec(d["value"]), "trust": d["trust"], "confidence": d["confidence"],
                    "vote_value": dec(d["weighted_vote_value"]), "decided_by": d["decided_by"]}
    return res
