"""A time-aware layer for agent memory: the fact is a value that CHANGES over sessions (a hidden Markov chain), not one
fixed truth. LIMINAL's training worlds assume a fixed truth; memory breaks that (SUMMARY AS, phase 1).

States: every value mentioned for the fact, plus UNSEEN ("changed to a value nobody mentioned": silent changes).
Transition per session: stay with 1-c, else move to any other value of the fact's vocabulary (UNSEEN takes the
unmentioned share). Emission of a mention of kind k saying x in state s: a_k if x == s, else (1-a_k)/(V-1).
a_k (how often each kind of mention states the value true at the time) and c (how often each fact changes) are
measured on DEV users, as a company would from past chats. Output: the posterior over the current value, including
P(UNSEEN) - the chance the stored answer is already out of date with nothing said about it.
Also confirmation counts: later mentions of another, independent kind agreeing with a value.
"""
from __future__ import annotations

import math
from collections import defaultdict

from .standard import visible

UNSEEN = "__unseen__"


class Temporal:
    def __init__(self, vocab_sizes: dict[str, int]):
        self.V = vocab_sizes
        self.a: dict[str, float] = {}
        self.c: dict[str, float] = {}

    def fit(self, users, keys, grid=(0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1)):
        hit, n = defaultdict(float), defaultdict(float)
        for u in users:
            for key in keys:
                for v in visible(u.mentions, key):
                    m = u.mentions[v["i"]]
                    n[v["shown"]] += 1; hit[v["shown"]] += m.value == m.true_then
        self.a = {k: min(max((hit[k] + 1) / (n[k] + 2), 0.02), 0.98) for k in n}
        for key in keys:                       # change rate: the c that best predicts dev users' current values
            best = max(grid, key=lambda c: sum(math.log(max(self.posterior(u, key, c).get(u.final[key], 1e-9), 1e-9))
                                               for u in users if visible(u.mentions, key)))
            self.c[key] = best
        return self

    def posterior(self, u, key, c=None, vis=None):
        vis = visible(u.mentions, key) if vis is None else vis
        if not vis:
            return {}
        c = self.c.get(key, 0.03) if c is None else c
        V = self.V[key]
        states = sorted({v["value"] for v in vis}, key=str) + [UNSEEN]
        n_unseen = max(V - (len(states) - 1), 1)
        p = {s: (1.0 / V if s != UNSEEN else n_unseen / V) for s in states}
        by_session = defaultdict(list)
        for v in vis:
            by_session[v["session"]].append(v)
        for t in range(u.sessions):
            if t:   # transition
                total = 1.0
                q = {}
                for s in states:
                    w_s = 1.0 if s != UNSEEN else n_unseen     # target weight among the V-1 other values
                    move_in = sum(p[r] * c * (w_s - (1 if s == UNSEEN and r == UNSEEN else 0)) / (V - 1) for r in states if r != s) \
                        + (p[s] * c * (n_unseen - 1) / (V - 1) if s == UNSEEN else 0.0)
                    q[s] = p[s] * (1 - c) + move_in
                z = sum(q.values()); p = {s: q[s] / z for s in states}
            for v in by_session.get(t, []):
                a = self.a.get(v["shown"], 0.5)
                for s in states:
                    p[s] *= a if v["value"] == s else (1 - a) / (V - 1)
                z = sum(p.values()) or 1.0; p = {s: p[s] / z for s in states}
        return p


def confirmations(vis, value):
    """How many later mentions of a DIFFERENT kind than the latest firm one agree with `value` (a slip or a fake
    announcement is rarely restated casually later; a real change usually is)."""
    firm = [v for v in vis if v["value"] == value and v["shown"] in ("update", "correction", "fell_through")]
    if not firm:
        return sum(1 for v in vis if v["value"] == value)
    t0 = max(v["session"] for v in firm)
    return sum(1 for v in vis if v["value"] == value and v["session"] > t0 and v["shown"] in ("passing", "third_party"))
