"""liminal/decide: pick the value to believe for each quantity from conflicting, sourced claims.

The executor (this file) groups claims into candidate values, builds the symbolic-workspace graph that the trained
LIMINAL model expects (one node per candidate value, one node per cross-check combination that reproduces the
check), and the model picks one candidate per quantity. Everything the model saw is returned as an audit trail.
"""
from __future__ import annotations

import itertools, math, re, sys, unicodedata
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from workspace_exp import C, G, N, Workspace, collate  # noqa: E402

RATES = [0.90, 0.72, 0.59, 0.43, 0.29]          # the reliability tiers LIMINAL was trained on
SOURCE_TYPES = {                                # default reliability by kind of source
    "official": 0.90, "government": 0.90, "regulator": 0.90, "audited": 0.90,
    "international": 0.72, "research": 0.72, "filing": 0.72, "invoice": 0.72,
    "news": 0.59, "industry": 0.59, "survey": 0.59,
    "company": 0.43, "marketplace": 0.43, "blog": 0.43, "unknown": 0.43,
    "social": 0.29, "forum": 0.29, "rumour": 0.29, "assumed": 0.29,
}
MAX_FACTORS = 48
MAX_ABS = 1e18                                  # largest magnitude accepted; products of 4 stay finite


def _finite(v):
    if v is None:
        return v
    if not math.isfinite(v):
        raise ValueError("must be a finite number (not NaN or infinity)")
    if abs(v) > MAX_ABS:
        raise ValueError(f"must be at most {MAX_ABS:g} in size")
    return v


class _In(BaseModel):
    """Request parts: unknown fields are accepted but reported back as warnings (a typo such as 'soruce_type'
    would otherwise silently fall back to a default)."""
    model_config = ConfigDict(extra="allow")
FALLBACK_BELOW = 0.6                             # model unsure AND disagrees with the vote -> use the vote
FALLBACK_RESPECTS_CHECKS = True                  # ... unless a matched cross-check supports the model's pick (SUMMARY BL)
MIN_INDEPENDENT = 1                              # 'trust' needs this many independent sources behind the pick (SUMMARY BR)
# A caller who sends no temperature has not calibrated: they get a safer policy (SUMMARY BT, chosen on dev over
# maths, receipts and the quality suite). Sending a fitted temperature, or setting Engine.temperature, restores the
# as-trained policy (min_independent 1). An explicit min_independent always wins.
# T=3 came first on dev by trusted errors alone but cost 18 points of GSM8K coverage and made two-source official
# figures 'check'; a built-in temperature bought little, so only the independence rule is on by default.
UNCALIBRATED_TEMPERATURE = 1.0
UNCALIBRATED_MIN_INDEPENDENT = 2
INDEPENDENT_CHECKS_COUNT = False                 # an independent check does not count as a source: counting it added trusted errors on dev (SUMMARY BR)
RECORD_MIN_INDEPENDENT = 2                       # record verdict: every pick backed by this many independent sources
STEPS_BASE, STEPS_PER_LINK, STEPS_MAX = 12, 8, 96   # adaptive reasoning steps (see steps_for)
COUNT_CAP = 3                                   # training worlds had at most 3 reports per quantity


class Quantity(_In):
    id: str = Field(max_length=80)
    label: str | None = Field(default=None, max_length=300)
    tolerance: float = Field(default=0.02, ge=0, le=0.5, description="values within this relative gap count as the same value")
    prefer_recent: bool = Field(default=False, description="a 'latest reading' figure: claims dated before the newest month are treated as stale")
    scope: dict[str, Any] | None = Field(default=None, description=(
        "what this quantity must count, e.g. {'place': 'Nigeria', 'survey': 2020, 'unit': 'businesses'}. A value can be "
        "a list of accepted values or {'min': .., 'max': ..}. Claims whose scope disagrees are excluded and reported."))
    scope_strict: bool = Field(default=False, description="also exclude claims that do not state a scope key this quantity sets")


class Claim(_In):
    _v = field_validator("value", "reliability")(classmethod(lambda cls, v: _finite(v)))
    quantity: str
    value: float
    source: str | None = Field(default=None, max_length=300)
    source_type: str | None = Field(default=None, description=f"one of {sorted(SOURCE_TYPES)}")
    reliability: float | None = Field(default=None, gt=0, lt=1, description="overrides source_type")
    evidence_id: str | None = Field(default=None, max_length=120)
    as_of: str | None = Field(default=None, max_length=40)
    scope: dict[str, Any] | None = Field(default=None, description="what this figure counts, as the source states it (same keys as the quantity's scope)")
    group: str | None = Field(default=None, max_length=120, description="claims that are not independent (the same model "
                              "sampled again, sites copying one report) share a group: agreeing claims in one group count once")


class Check(_In):
    _v = field_validator("value", "scale")(classmethod(lambda cls, v: _finite(v)))
    kind: Literal["sum", "diff", "product"]
    quantities: list[str] = Field(min_length=2, max_length=4)
    value: float
    scale: float = Field(default=1.0, description="multiplies the combined value (e.g. to convert units)")
    tolerance: float = Field(default=0.01, ge=0, le=0.5, description="relative gap allowed between the check and a combination")
    source: str | None = None
    source_type: str | None = None
    reliability: float | None = Field(default=None, gt=0, lt=1)


class Bound(_In):
    """A figure the quantity cannot exceed (max) or fall below (min): a count of a wider group is a ceiling, e.g. all
    Lagos residents for 'working adults on the Lagos mainland'. Applied by code, not by the model (LIMINAL was trained
    on equalities): a claim outside a bound is excluded when the bound's source is at least as reliable as the claim;
    a weaker bound only warns and makes the decision 'check'."""
    quantity: str
    max: float | None = None
    min: float | None = None
    tolerance: float = Field(default=0.02, ge=0, le=0.5)
    source: str | None = Field(default=None, max_length=300)
    source_type: str | None = None
    reliability: float | None = Field(default=None, gt=0, lt=1)
    evidence_id: str | None = Field(default=None, max_length=120)

    _v = field_validator("max", "min")(classmethod(lambda cls, v: _finite(v)))

    @model_validator(mode="after")
    def _one_side(self):
        if self.max is None and self.min is None:
            raise ValueError("a bound needs max or min")
        if self.max is not None and self.min is not None and self.min > self.max:
            raise ValueError(f"min {self.min:g} is above max {self.max:g}")
        return self


class DecideRequest(_In):
    quantities: list[Quantity] | None = None
    claims: list[Claim] = Field(min_length=1, max_length=2000)
    checks: list[Check] = Field(default_factory=list, max_length=200)
    bounds: list[Bound] = Field(default_factory=list, max_length=200)
    # calibration: a softmax temperature fitted on your own labelled examples (scripts/fit_temperature.py).
    # >1 makes confidences less sure, <1 more sure; it moves 'confidence' and so the trust label, rarely the pick.
    temperature: float | None = Field(default=None, ge=0.25, le=8.0)
    # 'trust' only when at least this many independent sources back the pick: claims count once per group (else per
    # source); stale claims do not count; a supporting cross-check from outside the pick's sources counts as one.
    min_independent: int | None = Field(default=None, ge=1, le=10)

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [q.id for q in self.quantities or []]
        if dup := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"quantity ids must be unique; repeated: {dup[:5]}")
        return self


def request_warnings(req: "DecideRequest", tested_links: int) -> list[str]:
    """Things that are legal but probably a mistake, reported back rather than silently decided."""
    w, have = [], {c.quantity for c in req.claims}
    declared = {q.id for q in req.quantities or []}
    if declared and (undeclared := sorted(have - declared)):
        w.append(f"claims for quantities not in 'quantities' were decided with default settings: {undeclared[:8]}")
    if empty := sorted(declared - have):
        w.append(f"quantities with no claims, so no decision: {empty[:8]}")
    for i, ch in enumerate(req.checks):
        if miss := [q for q in ch.quantities if q not in have]:
            w.append(f"checks[{i}] names quantities with no claims ({miss[:4]}); it cannot constrain anything")
        if len(set(ch.quantities)) < len(ch.quantities):
            w.append(f"checks[{i}] names the same quantity twice; it is counted twice")
        if ch.kind == "diff" and len(ch.quantities) != 2:
            w.append(f"checks[{i}] is a diff of {len(ch.quantities)} quantities; a diff uses the first two")
    for i, b in enumerate(req.bounds):
        if b.quantity not in have:
            w.append(f"bounds[{i}] is for '{b.quantity}', which has no claims")
    parts = [("request", req)] + [(f"quantities[{i}]", q) for i, q in enumerate(req.quantities or [])] + \
            [(f"claims[{i}]", c) for i, c in enumerate(req.claims)] + [(f"checks[{i}]", c) for i, c in enumerate(req.checks)] + \
            [(f"bounds[{i}]", b) for i, b in enumerate(req.bounds)]
    extra = [f"{where}.{k}" for where, m in parts for k in (m.model_extra or {})]
    if extra:
        w.append(f"unknown fields ignored: {extra[:8]}" + (f" and {len(extra) - 8} more" if len(extra) > 8 else ""))
    if req.checks:
        qs = sorted(have)
        depth = chain_depth(req, qs) if len(qs) <= 400 else 0
        if depth > tested_links:
            w.append(f"a chain of {depth} cross-check links is longer than this model is tested on ({tested_links}); "
                     "answers there are labelled 'check'" + (" - try liminal/decide-2" if tested_links < 32 else ""))
    return w


def bound_breach(value: float, b: "Bound") -> str:
    """'' when value is inside the bound (with its tolerance), else why not."""
    if b.max is not None and value > b.max * (1 + b.tolerance):
        return f"above the ceiling {b.max:,.6g} ({b.source or 'bound'})"
    if b.min is not None and value < b.min * (1 - b.tolerance):
        return f"below the floor {b.min:,.6g} ({b.source or 'bound'})"
    return ""


def reliability(x) -> float:
    if x.reliability is not None:
        return float(x.reliability)
    return SOURCE_TYPES.get((x.source_type or "unknown").lower(), 0.43)


def tier(r: float) -> int:
    return min(range(len(RATES)), key=lambda t: abs(RATES[t] - r))


def _decimals(v: float) -> int:
    """the precision a figure was reported at: 2 for 13.92, -5 for 39,700,000"""
    t = f"{abs(v):.10f}".rstrip("0")
    if not t.endswith("."):
        return len(t.split(".")[1])
    i = t[:-1]
    return -(len(i) - len(i.rstrip("0"))) if i.strip("0") else 0


def _rounding(a: float, b: float) -> bool:
    """True when one of the two is the other rounded to its own reported precision"""
    for x, y in ((a, b), (b, a)):
        d = _decimals(y)
        if d < _decimals(x) and abs(round(x, d) - y) <= 1e-9 * max(1.0, abs(y)):
            return True
    return False


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _same(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


def _weight(r: float) -> float:
    """Evidence one claim adds for its value: log P(says v | v true) - log P(says v | v false), with wrong
    claims spread over 2 rival values (the model LIMINAL was trained on). Positive for every claim."""
    r = min(max(r, 0.02), 0.98)
    return math.log(r / ((1 - r) / 2))


STALE_R = 0.29  # a stale reading of a 'latest' figure counts as weakly as a rumour


def _month(as_of: str | None) -> str | None:
    if not as_of:
        return None
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?", as_of.strip())
    return f"{m.group(1)}-{int(m.group(2) or 1):02d}" if m else None


def effective(req: "DecideRequest", qs: dict) -> tuple[list[float], list[bool]]:
    """Reliability of every claim after the prefer_recent rule; and which claims were marked stale."""
    rel = [reliability(c) for c in req.claims]
    stale = [False] * len(req.claims)
    newest = {}
    for c in req.claims:
        m = _month(c.as_of)
        if m and qs[c.quantity].prefer_recent:
            newest[c.quantity] = max(newest.get(c.quantity, m), m)
    for k, c in enumerate(req.claims):
        m = _month(c.as_of)
        if c.quantity in newest and m and m < newest[c.quantity]:
            rel[k] = min(rel[k], STALE_R); stale[k] = True
    return rel, stale


class Engine:
    def __init__(self, path: Path, slots: int | None = None, quantities: int | None = None,
                 max_factors: int | None = None, steps: tuple[int, int, int] | None = None, fit_batch: bool = False,
                 features: str = "v1"):
        """slots / quantities / max_factors: graph size limits per chunk (defaults: the trained N, G, MAX_FACTORS).
        steps: (base, per link, max) for steps_for (default STEPS_BASE, STEPS_PER_LINK, STEPS_MAX)."""
        self.limits = {"slots": slots, "quantities": quantities, "max_factors": max_factors, "steps": steps}
        self.fit_batch = fit_batch          # size each forward pass to the chunk (padding does not change the result)
        # v1: 5 reliability tiers, counts capped at 3 (decide, decide-2). v2: full evidence per candidate (summed
        # log-odds, uncapped counts, max/mean reliability; src/data/many_reports.feat_v2) for many-report requests.
        self.features = features
        self.temperature = None             # deployment calibration; None = uncalibrated (UNCALIBRATED_* apply)
        self.model = Workspace("liminal", steps=12)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval()

    def _lim(self, name):
        """This engine's limit, or the module default (read at call time, so tests can still patch N/G)."""
        v = (getattr(self, "limits", None) or {}).get(name)
        if v is not None:
            return v
        return {"slots": N, "quantities": G, "max_factors": MAX_FACTORS,
                "steps": (STEPS_BASE, STEPS_PER_LINK, STEPS_MAX)}[name]

    # ------------------------------------------------------------------ candidates
    def _candidates(self, req: DecideRequest):
        qs = {q.id: q for q in (req.quantities or [])}
        for c in req.claims:
            qs.setdefault(c.quantity, Quantity(id=c.quantity))
        order = list(qs)
        groups = {qid: [] for qid in order}          # qid -> list of clusters {value, claims}
        for k, c in enumerate(req.claims):
            tol = qs[c.quantity].tolerance
            for cl in groups[c.quantity]:
                if _same(cl["anchor"], c.value, tol):
                    cl["claims"].append(k); break
            else:
                groups[c.quantity].append({"anchor": c.value, "claims": [k]})
        notes = {}
        self.rel, self.stale = effective(req, qs)
        self.dropped = {}                              # qid -> evidence (summed weights) of the values cut by the cap
        for qid, cls in groups.items():
            for cl in cls:
                # representative value: the exact value with the most evidence inside the cluster (summed claim
                # weights), then the most reliable, then most recent claim's. Before 2026-12-29 it was simply the most
                # reliable claim's value, so one slightly-off reading (680,339) could replace four exact ones (680,500).
                by = {}
                for k in cl["claims"]:
                    by.setdefault(req.claims[k].value, []).append(k)
                best = max(cl["claims"], key=lambda k: (sum(_weight(self.rel[j]) for j in by[req.claims[k].value]),
                                                        self.rel[k], _month(req.claims[k].as_of) or "", -k))
                cl["value"] = req.claims[best].value
                # how settled the exact value is inside the cluster: the best other exact value's evidence relative to
                # the reported one (claims within the tolerance count as agreeing on the figure, not on its digits)
                ex = {v: sum(_weight(self.rel[j]) for j in ks) for v, ks in by.items()}
                top = ex[cl["value"]]
                # a rounded report of the same figure (39.7M for 39,654,385) is agreement, not a rival
                rivals = {v: w for v, w in ex.items() if v != cl["value"] and not _rounding(v, cl["value"])}
                cl["inner"] = max(rivals.values(), default=0.0) / max(top, 1e-9)
                cl["inner_value"] = max(rivals, key=rivals.get, default=None)
                # one piece of evidence per group: keep the most reliable claim of each group (all are still cited)
                cl["cited"] = list(cl["claims"]); seen = set(); ev = []
                for k in sorted(cl["claims"], key=lambda k: -self.rel[k]):
                    g = req.claims[k].group
                    if g is None or g not in seen:
                        ev.append(k); seen.add(g)
                cl["claims"] = sorted(ev)
                cl["support"] = sum(_weight(self.rel[k]) for k in cl["claims"])
            cls.sort(key=lambda cl: -cl["support"])
            if len(cls) > C:
                notes[qid] = f"{len(cls)} distinct values; the {C} best-supported were weighed, the rest dropped"
                self.dropped[qid] = sum(cl["support"] for cl in cls[C:])
                groups[qid] = cls[:C]
        order = [q for q in order if groups[q]]       # a declared quantity with no claims has nothing to decide
        return qs, order, groups, notes

    # ------------------------------------------------------------------ graph
    def _graph(self, req, order, groups):
        nodes, gidx, edges = [], [], []
        for qid in order:
            g = []
            for cl in groups[qid]:
                if getattr(self, "features", "v1") == "v2":
                    from src.data.many_reports import feat_v2
                    ag = [self.rel[k] for k in cl["claims"]]
                    ds = [self.rel[k] for cl2 in groups[qid] if cl2 is not cl for k in cl2["claims"]]
                    nodes.append({"kind": "cand", "v": cl["value"], "feat": feat_v2(ag, ds, len(groups[qid]))}); g.append(len(nodes) - 1)
                    continue
                agree, dis = [0] * 5, [0] * 5
                for cl2 in groups[qid]:
                    for k in cl2["claims"]:
                        t = tier(self.rel[k])
                        (agree if cl2 is cl else dis)[t] += 1
                agree = [min(x, COUNT_CAP) for x in agree]; dis = [min(x, COUNT_CAP) for x in dis]
                nodes.append({"kind": "cand", "v": cl["value"], "feat": agree + dis + [len(groups[qid]) / 3.0]}); g.append(len(nodes) - 1)
            gidx.append(g)
        for i in range(len(gidx)):
            for a in gidx[i]:
                for b in gidx[i]:
                    if a != b:
                        edges.append((a, b, "rival"))
        pos = {qid: i for i, qid in enumerate(order)}
        used = 0
        for ci, ch in enumerate(req.checks):
            if any(q not in pos for q in ch.quantities):
                continue
            t = [0] * 5; t[tier(reliability(ch))] = 1
            for combo in itertools.product(*[gidx[pos[q]] for q in ch.quantities]):
                vals = [groups[ch.quantities[j]][gidx[pos[ch.quantities[j]]].index(n)]["value"] for j, n in enumerate(combo)]
                v = vals[0] - vals[1] if ch.kind == "diff" else math.prod(vals) if ch.kind == "product" else sum(vals)
                if _same(v * ch.scale, ch.value, ch.tolerance) and used < self._lim("max_factors"):
                    nodes.append({"kind": "factor", "check": ci, "feat": t + [len(ch.quantities) / 3.0, 1.0, 0, 0, 0, 0]})
                    used += 1
                    for n in combo:
                        edges.append((n, len(nodes) - 1, "supports"))
        return {"nodes": nodes, "groups": gidx, "edges": edges}

    def _components(self, req, order):
        """Split quantities into independent chunks the model can take (<= G quantities, <= N nodes)."""
        parent = {q: q for q in order}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for ch in req.checks:
            qs = [q for q in ch.quantities if q in parent]
            for a, b in zip(qs, qs[1:]):
                parent[find(a)] = find(b)
        comps = {}
        for q in order:
            comps.setdefault(find(q), []).append(q)
        chunks = []
        for comp in comps.values():
            for i in range(0, len(comp), self._lim("quantities")):
                chunks.append(comp[i:i + self._lim("quantities")])
        merged, cur = [], []
        for ch in chunks:                              # pack small independent chunks together
            if len(cur) + len(ch) <= self._lim("quantities"):
                cur += ch
            else:
                merged.append(cur); cur = list(ch)
        if cur:
            merged.append(cur)
        return merged

    # ------------------------------------------------------------------ decide
    def decide(self, req: DecideRequest) -> dict:
        out = self._decide_filtered(req)
        out["record"] = record_verdict(req, out["decisions"])
        cal = req.temperature is not None or getattr(self, "temperature", None) is not None
        out["calibration"] = ({"calibrated": True, "temperature": req.temperature or self.temperature,
                               "min_independent": req.min_independent or MIN_INDEPENDENT} if cal else
                              {"calibrated": False, "temperature": UNCALIBRATED_TEMPERATURE,
                               "min_independent": req.min_independent or UNCALIBRATED_MIN_INDEPENDENT,
                               "note": "no temperature sent: the safe default applies (fewer 'trust' labels). Fit one on "
                                       "your own labelled examples (scripts/fit_temperature.py) and send it to use the "
                                       "model as trained."})
        if w := request_warnings(req, getattr(self, "tested_links", 8)):
            out["warnings"] = w
        return out

    def _decide_filtered(self, req: DecideRequest) -> dict:
        """Scope filter (if any quantity sets a scope), then the model. Without scopes this is exactly _decide."""
        scoped = {q.id: q for q in (req.quantities or []) if q.scope}
        if not scoped and not req.bounds:
            return self._decide(req)
        bounds: dict[str, list[Bound]] = {}
        for bd in req.bounds:
            bounds.setdefault(bd.quantity, []).append(bd)
        keep, excluded, warn = [], {}, {}
        for k, c in enumerate(req.claims):
            q = scoped.get(c.quantity)
            ok, why = scope_match(q.scope, c.scope or {}, q.scope_strict) if q else (True, "")
            by = "scope"
            if ok:
                for bd in bounds.get(c.quantity, []):
                    if breach := bound_breach(c.value, bd):
                        if reliability(bd) >= reliability(c):   # a bound at least as reliable as the claim wins
                            ok, why, by = False, breach, "bound"
                            break
                        warn.setdefault(c.quantity, []).append(
                            {"claim": k, "value": c.value, "reason": breach + ", a weaker source than the claim"})
            if ok:
                keep.append(k)
            else:
                excluded.setdefault(c.quantity, []).append(
                    {"claim": k, "source": c.source, "value": c.value, "scope": c.scope, "reason": why, "by": by})
        kept_q = {req.claims[k].quantity for k in keep}
        empty = [q for q in {*scoped, *excluded} if q not in kept_q]
        out = {"decisions": [], "engine": "liminal-workspace-v1", "tiers": RATES}
        if keep:
            sub = req.model_copy(update={"claims": [req.claims[k] for k in keep],
                                         "quantities": [q for q in (req.quantities or []) if q.id not in empty]})
            out = self._decide(sub)
            for d in out["decisions"]:
                for cand in d["candidates"]:
                    for cite in cand["supported_by"]:
                        cite["claim"] = keep[cite["claim"]]          # back to the caller's claim numbering
        labels = {q.id: q.label for q in (req.quantities or [])}
        for d in out["decisions"]:
            q = d["quantity"]
            d["excluded"] = excluded.get(q, [])
            if q in bounds:
                d["bounds"] = [{"max": bd.max, "min": bd.min, "source": bd.source, "evidence_id": bd.evidence_id}
                               for bd in bounds[q]]
            if d.get("value") is not None and any(_same(w["value"], d["value"], 0.02) for w in warn.get(q, [])):
                d["trust"] = "check"
                d.setdefault("reasons", []).append("the picked value breaks a bound from a weaker source; verify")
                d["bound_warnings"] = warn[q]
        for q in empty:
            kinds = {x["by"] for x in excluded.get(q, [])}
            out["decisions"].append({"quantity": q, "label": labels.get(q), "value": None, "confidence": 0.0,
                                     "trust": "check",
                                     "reasons": ["no claim matches this quantity's scope" if kinds == {"scope"}
                                                 else "every claim is outside a bound or this quantity's scope"],
                                     "decided_by": "scope filter" if kinds == {"scope"} else "scope and bounds",
                                     "weighted_vote_value": None, "candidates": [], "excluded": excluded.get(q, [])})
        return out

    def _decide(self, req: DecideRequest) -> dict:
        qs, order, groups, notes = self._candidates(req)
        out = []
        for chunk in self._components(req, order):
            sub = {q: groups[q] for q in chunk}
            g = self._graph(req, chunk, sub)
            while len(g["nodes"]) > self._lim("slots") and req.checks:  # too many cross-check nodes: drop checks for this chunk
                g = self._graph(DecideRequest(claims=req.claims, quantities=req.quantities, checks=[]), chunk, sub)
                notes.setdefault("_", "cross-checks dropped for a large group")
            if len(g["nodes"]) > self._lim("slots"):
                raise ValueError("too many candidate values in one request; split it")
            world = {"Q": len(chunk), "graph": g, "slot": list(range(len(g["nodes"]))),
                     "true": [sub[q][0]["value"] for q in chunk], "cands": [[cl["value"] for cl in sub[q]] for q in chunk]}
            self.model.steps = steps_for(req, chunk, *self._lim("steps"))
            with torch.no_grad():
                if getattr(self, "fit_batch", False):
                    n_, g_ = -(-len(g["nodes"]) // 16) * 16, len(chunk)
                else:
                    n_, g_ = self._lim("slots"), self._lim("quantities")
                lg = self.model(collate([world], n=n_, g=g_))[0]   # [G, C]
            for qi, qid in enumerate(chunk):
                cls = sub[qid]
                calibrated = req.temperature is not None or getattr(self, "temperature", None) is not None
                temp = req.temperature or getattr(self, "temperature", None) or UNCALIBRATED_TEMPERATURE
                p = torch.softmax(lg[qi, :len(cls)] / temp, -1).tolist()
                pick = max(range(len(cls)), key=lambda i: p[i])
                vote = max(range(len(cls)), key=lambda i: cls[i]["support"])
                n_claims = sum(len(cl["claims"]) for cl in cls)
                reason, fallback = [], False
                # a tied vote carries no information, so it never overrides the model
                # a check counts only if it is independent of the pick's own claims: an agent's own arithmetic always
                # agrees with its own readings, so it cannot vouch for them (CORD receipt test71, SUMMARY BL)
                own = {req.claims[k].source for k in cls[pick]["claims"]} | {req.claims[k].group for k in cls[pick]["claims"]}
                checked = FALLBACK_RESPECTS_CHECKS and any(
                    k == "supports" and a == g["groups"][qi][pick] and req.checks[g["nodes"][f]["check"]].source not in own
                    for a, f, k in g["edges"])
                if (pick != vote and p[pick] < FALLBACK_BELOW and cls[vote]["support"] > cls[pick]["support"] + 1e-9
                        and not checked):
                    reason.append(f"too close to call ({p[pick]:.2f}); used the reliability-weighted vote instead")
                    pick, fallback = vote, True
                best_rel = max(self.rel[k] for k in cls[pick]["claims"])
                conf = p[pick]
                trust = "trust" if (not fallback and (conf >= 0.9 or (conf >= 0.8 and pick == vote))
                                    and (n_claims > 1 or best_rel >= 0.72)) else "check"
                # values cut by the candidate cap were never weighed: if they carry real evidence (at least half the
                # pick's), the pick cannot be trusted (quality suite, inflation question; SUMMARY BM)
                if trust == "trust" and cls[pick].get("inner", 0.0) >= 0.5:
                    trust = "check"
                    reason.append(f"sources within the tolerance disagree on the exact value ({_fmt(cls[pick]['value'])} vs "
                                  f"{_fmt(cls[pick]['inner_value'])}); set a smaller tolerance to weigh them apart")
                cut = self.dropped.get(qid, 0.0)
                if trust == "trust" and cut >= 0.5 * cls[pick]["support"]:
                    trust = "check"
                    reason.append("other values with real support were not weighed (too many distinct values)")
                need = req.min_independent or (MIN_INDEPENDENT if calibrated else UNCALIBRATED_MIN_INDEPENDENT)
                indep = independent_sources(req, cls[pick].get("cited", cls[pick]["claims"]), self.stale) + \
                    (1 if INDEPENDENT_CHECKS_COUNT and checked else 0)
                if trust == "trust" and indep < need:
                    trust = "check"
                    reason.append(f"only {indep} independent source{'s back' if indep != 1 else ' backs'} this value; "
                                  f"{need} needed for trust (claims sharing a group or source count once)")
                if pick != vote:
                    reason.append("LIMINAL overruled the reliability-weighted vote (cross-checks or source mix)")
                if conf < 0.8 and not fallback:
                    reason.append(f"low confidence ({conf:.2f})")
                if n_claims == 1 and best_rel < 0.72:
                    reason.append("only one claim, from a weak source")
                cands = []
                for i, cl in enumerate(cls):
                    cands.append({"value": cl["value"], "probability": round(p[i], 4),
                                  "supported_by": [_cite(req.claims[k], k, self.rel[k], self.stale[k]) for k in cl.get("cited", cl["claims"])]})
                out.append({"quantity": qid, "label": qs[qid].label, "value": cls[pick]["value"], "steps": self.model.steps,
                            "confidence": round(conf, 4), "trust": trust, "reasons": reason, "decided_by": "weighted vote (fallback)" if fallback else "liminal",
                            "weighted_vote_value": cls[vote]["value"], "candidates": cands,
                            **({"note": notes[qid]} if qid in notes else {})})
        for qid, q in qs.items():
            if not groups[qid]:
                out.append({"quantity": qid, "label": q.label, "value": None, "confidence": 0.0, "trust": "check",
                            "reasons": ["no claims for this quantity"], "decided_by": "no claims",
                            "weighted_vote_value": None, "candidates": []})
        return {"decisions": out, "engine": "liminal-workspace-v1", "tiers": RATES}


def _scope_words(s: str) -> str:
    """Case-folded words in any script. Letters, combining marks (tone marks, vowel signs), digits and currency signs
    count; everything else separates words. Text with none of those (such as '%') is compared as it stands."""
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFC", s).casefold())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")        # invisible joiners and direction marks
    out = "".join(f" {ch} " if unicodedata.category(ch) == "Sc" else ch if unicodedata.category(ch)[0] in "LMN" else " "
                  for ch in s)
    return " ".join(out.split()) or s.strip()


def _scope_norm(x):
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return _scope_words(str(x))


def _scope_value_ok(have, want) -> bool:
    if isinstance(want, dict):                       # numeric range
        try:
            h = float(str(have).replace(",", ""))
        except ValueError:
            return False
        return (want.get("min") is None or h >= float(want["min"])) and (want.get("max") is None or h <= float(want["max"]))
    for w in (want if isinstance(want, list) else [want]):
        a, b = _scope_norm(have), _scope_norm(w)
        if a == b:
            return True
        if isinstance(a, str) and isinstance(b, str) and b and set(b.split()) <= set(a.split()):
            return True                              # every word the quantity asks for appears in the claim's scope
    return False


def scope_match(qscope: dict, cscope: dict, strict: bool = False) -> tuple[bool, str]:
    """Does a claim's stated scope fit the quantity's? Keys the claim leaves out pass unless strict."""
    folded = {_scope_words(str(k)): v for k, v in cscope.items()}
    for key, want in qscope.items():
        have = cscope[key] if key in cscope else folded.get(_scope_words(str(key)))
        if have in (None, ""):
            if strict:
                return False, f"does not state {key}"
            continue
        if not _scope_value_ok(have, want):
            return False, f"{key} is {have!r}, this quantity needs {want!r}"
    return True, ""


def chain_depth(req: "DecideRequest", chunk: list[str]) -> int:
    """Longest chain of cross-check links (graph diameter) among the quantities solved together."""
    inq = set(chunk); adj = {q: set() for q in chunk}
    for ch in req.checks:
        qs = [q for q in ch.quantities if q in inq]
        for a in qs:
            adj[a].update(b for b in qs if b != a)
    best = 0
    for src in chunk:
        dist = {src: 0}; frontier = [src]
        while frontier:
            nxt = []
            for a in frontier:
                for b in adj[a]:
                    if b not in dist:
                        dist[b] = dist[a] + 1; nxt.append(b)
            frontier = nxt
        best = max(best, max(dist.values()))
    return best


def steps_for(req: "DecideRequest", chunk: list[str], base: int | None = None, per_link: int | None = None,
              cap: int | None = None) -> int:
    """Reasoning steps for a chunk: the trained 12 for shallow problems, about 8 per link for long chains of checks.
    More steps never hurt this model (SUMMARY AE: accuracy is flat or rising from T 12 to 48), so this is safe to
    over-provision; capped for latency."""
    base = STEPS_BASE if base is None else base
    per_link = STEPS_PER_LINK if per_link is None else per_link
    cap = STEPS_MAX if cap is None else cap
    return int(min(cap, max(base, per_link * chain_depth(req, chunk))))


def independent_sources(req: "DecideRequest", claims: list[int], stale: dict | list | None = None) -> int:
    """how many independent sources back a value: one per group, else per source, else per claim; stale claims skipped"""
    keys = set()
    for k in claims:
        if stale is not None and stale[k]:
            continue
        c = req.claims[k]
        keys.add(("g", c.group) if c.group is not None else ("s", c.source) if c.source is not None else ("k", k))
    return len(keys)


def _combine(kind: str, vals: list[float]) -> float:
    return vals[0] - vals[1] if kind == "diff" else math.prod(vals) if kind == "product" else sum(vals)


def record_verdict(req: "DecideRequest", decisions: list[dict]) -> dict:
    """One verdict for the whole request (a receipt, a form, a report): 'trust' only if
    1. every field is 'trust';
    2. the picked figures add up: for each relation sent as checks (same kind, quantities and scale), at least one of
       the sent checks holds with the picked values (readers that misread a figure send checks with their own reading);
    3. independent readers agree: every pick is backed by at least RECORD_MIN_INDEPENDENT independent sources
       (claims sharing a group count once, else claims sharing a source; stale claims do not count)."""
    reasons = []
    picks = {d["quantity"]: d["value"] for d in decisions if d.get("value") is not None}
    unsure = [d["quantity"] for d in decisions if d.get("trust") != "trust"]
    if unsure:
        reasons.append(f"{len(unsure)} of {len(decisions)} field{'s' if len(decisions) != 1 else ''} not trusted: "
                       + ", ".join(unsure[:10]) + (" ..." if len(unsure) > 10 else ""))
    rel_ok, rel_bad, rel_open = 0, [], []
    relations: dict[tuple, list] = {}
    for ch in req.checks:
        relations.setdefault((ch.kind, tuple(ch.quantities), ch.scale), []).append(ch)
    for (kind, qids, scale), chs in relations.items():
        name = (" - " if kind == "diff" else " x " if kind == "product" else " + ").join(qids)
        if any(q not in picks for q in qids):
            rel_open.append(name); continue
        got = _combine(kind, [picks[q] for q in qids]) * scale
        if any(_same(got, ch.value, ch.tolerance) for ch in chs):
            rel_ok += 1
        else:
            rel_bad.append(f"{name} = {_fmt(got)}, checks say {', '.join(sorted({_fmt(ch.value) for ch in chs}))}")
    if rel_bad:
        reasons.append("picked figures do not add up: " + "; ".join(rel_bad[:5]))
    if rel_open:
        reasons.append("cannot verify (no value picked for a figure it needs): " + "; ".join(rel_open[:5]))
    alone = []
    for d in decisions:
        if d.get("value") is None:
            continue
        cand = next((c for c in d.get("candidates", []) if c["value"] == d["value"]), None)
        ks = [c["claim"] for c in cand["supported_by"] if not c.get("stale")] if cand else []
        n = independent_sources(req, ks)
        if n < RECORD_MIN_INDEPENDENT:
            alone.append(f"{d['quantity']} ({n})")
    if alone:
        reasons.append(f"fewer than {RECORD_MIN_INDEPENDENT} independent sources agree on: " + ", ".join(alone[:10]))
    if not decisions:
        reasons.append("nothing was decided")
    return {"trust": "check" if reasons else "trust",
            "reasons": reasons or ["every field trusted, the figures add up and independent sources agree on each"],
            "fields": len(decisions), "trusted_fields": len(decisions) - len(unsure),
            "checks": {"relations": len(relations), "hold": rel_ok, "fail": len(rel_bad), "unverifiable": len(rel_open)}}


def _cite(c: Claim, k: int, rel: float, stale: bool) -> dict:
    return {"claim": k, "source": c.source, "source_type": c.source_type, "reliability": round(rel, 2),
            "tier": tier(rel), "stale": stale, "evidence_id": c.evidence_id, "as_of": c.as_of, "value": c.value}
