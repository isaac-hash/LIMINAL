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
        import os
        from liminal_api import decide as D
        path = os.environ.get("MEMORY_MODEL", str(REPO / "models" / "api" / "decide_liminal.pt"))
        kw = dict(slots=160, quantities=48, max_factors=400, steps=(12, 3, 160), fit_batch=True) \
            if os.environ.get("MEMORY_ENGINE") == "decide2" else {}
        _engine = (D, D.Engine(Path(path), **kw))
    return _engine


def age_bucket(session, n_sessions):
    age = n_sessions - 1 - session
    return "recent" if age < 5 else ("mid" if age < 15 else "old")


ASSERTIVE = FIRM_SHOWN | {"passing"}   # mentions that state the user's own current value (not plans, views, guesses)


def features(vis, n_sessions, v2=False):
    """One feature tuple per visible mention: (phrasing, superseded by a later firm statement, age).
    v2 (phase 2) adds: contradicted by a LATER assertive mention of another value, firm or casual - an old value
    repeated after a quiet change is otherwise indistinguishable from the current one."""
    out = []
    for v in vis:
        sup = any(w["session"] > v["session"] and w["shown"] in FIRM_SHOWN and w["value"] != v["value"] for w in vis)
        f = (v["shown"], sup, age_bucket(v["session"], n_sessions))
        if v2:
            later = any(w["session"] > v["session"] and w["shown"] in ASSERTIVE and w["value"] != v["value"] for w in vis)
            f = f + (later,)   # (tried: one casual mention may not overturn a firm one; cost accuracy, SUMMARY AT)
        out.append(f)
    return out


def dedupe(vis):
    """Echoes count once: of several mentions with the same value and the same phrasing, keep the newest."""
    seen, out = set(), []
    for v in reversed(vis):
        k = (v["value"], v["shown"])
        if k not in seen:
            seen.add(k)
            out.append(v)
    return list(reversed(out))


class StillCurrent:
    """P(the picked value is still the current one | how long since it was last asserted, which fact), measured on
    past users. Catches silent changes: an old, unrepeated value of a fact that changes often is not 'trust'."""

    BUCKETS = (2, 5, 10, 15, 20, 99)

    def __init__(self):
        self.n, self.hit = defaultdict(float), defaultdict(float)

    @classmethod
    def bucket(cls, age):
        return next(b for b in cls.BUCKETS if age <= b)

    def fit(self, users, keys):
        for u in users:
            for key in keys:
                vis = visible(u.mentions, key)
                for val in {v["value"] for v in vis if v["shown"] in ASSERTIVE}:
                    last = max(v["session"] for v in vis if v["value"] == val and v["shown"] in ASSERTIVE)
                    # only values that were true when last asserted: is such a value still true now?
                    m = [u.mentions[v["i"]] for v in vis if v["value"] == val and v["session"] == last]
                    if not any(x.true_then == val for x in m):
                        continue
                    f = (key, self.bucket(u.sessions - 1 - last))
                    self.n[f] += 1
                    self.hit[f] += val == u.final[key]
        return self

    def __call__(self, key, vis, value, n_sessions):
        last = [v["session"] for v in vis if v["value"] == value and v["shown"] in ASSERTIVE]
        if not last:
            return 0.0
        f = (key, self.bucket(n_sessions - 1 - max(last)))
        return (self.hit[f] + 1) / (self.n[f] + 2) if self.n.get(f) else 0.5


class ReliabilityTable:
    """P(a mention's value is the CURRENT value | phrasing, superseded, age), measured on past users."""

    def __init__(self, prior=(1.0, 1.0)):
        self.hits, self.n, self.prior = defaultdict(float), defaultdict(float), prior

    def fit(self, users, keys, v2=False):
        self.v2 = v2
        for u in users:
            for key in keys:
                vis = visible(u.mentions, key)
                if v2:
                    vis = dedupe(vis)
                for v, f in zip(vis, features(vis, u.sessions, v2)):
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
            hs = sum(self.hits[g] for g in self.n if g[:2] == f[:2] and g[3:] == f[3:])
            ns = sum(self.n[g] for g in self.n if g[:2] == f[:2] and g[3:] == f[3:])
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
        v2 = getattr(table, "v2", False)
        vis = visible(user.mentions, key)
        if v2:
            vis = dedupe(vis)
        for v, f in zip(vis, features(vis, user.sessions, v2)):
            claims.append({"quantity": key, "value": _code(v["value"], codes), "reliability": table(f),
                           "source": f"{f[0]} (session {v['session']})", "evidence_id": f"m{v['i']}"})
        decode[key] = {c: val for val, c in codes.items()}
    for total, parts in PARTS.items():
        if all(p in keys for p in parts):
            vis = visible(user.mentions, total)
            if getattr(table, "v2", False):
                vis = dedupe(vis)
            for v, f in zip(vis, features(vis, user.sessions, getattr(table, "v2", False))):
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
