"""Stage 7: paged reachability episodes (ProsQA-style graphs split into pages).

An episode is one taxonomy DAG delivered as ``K`` pages. A page fits in the latent
graph (at most ``MAX_PAGE_NODES`` entities); the whole graph does not.

Page structure
--------------
* ``m`` (2 or 3) **regions**, all drawn from the same law: a source in layer 0 and
  ``H`` layers below it; every node in layer ``k >= 1`` has 1-2 parents in layer
  ``k - 1`` of its own region, so its distance from the region's source is exactly ``k``.
* **Side sources**: fresh in-degree-0 nodes that point into region nodes (any region).
  They are never reached; they make the regions connected when direction is ignored,
  so undirected connectivity does not answer the question.
* A region is reached from the root **iff its source is**. The source is the root
  (page 0), an **exit portal** of an earlier page (reached or not), or a fresh node.
  Whether a portal is reached is not visible inside the page: reached and unreached
  regions are generated identically, so a model with no memory is at chance on every
  question whose answer depends on a portal (``span >= 1``).
* **Exits**: 1-2 non-option nodes per region become portals; each is used as the source
  of at most one region of a later page.
* **Question** (pages with at least one reached and one unreached region): the target
  is in the last layer of a reached region, the negative option in the last layer of
  an unreached region. Both are sinks with the same in-degree.

``span`` of a question = number of portals on the chain from the root to the target's
region (0 on the root's page). Edges are ``[src, dst]`` meaning "every src is a dst";
reachability flows src -> dst, as in ``prosqa_synth``.

Everything here is plain Python (no torch): generator, validator, oracles and the
rule-based leakage probes used by ``scripts/stage7_data_checks.py``.
"""
from __future__ import annotations

import random
import re
from collections import OrderedDict, deque
from typing import Any

MAX_PAGE_NODES = 32      # the latent graph's slot count
P_UNREACHED_PORTAL = 0.8  # an unreached region's source is an earlier (unreached) exit when one is pending


class PagedGenerationError(RuntimeError):
    """Raised when a generated episode violates a structural invariant."""


def _bfs(adj: dict[int, list[int]], starts) -> dict[int, int]:
    dist = {s: 0 for s in starts}
    q = deque(starts)
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _adj(edges) -> dict[int, list[int]]:
    adj: dict[int, list[int]] = {}
    for s, d in edges:
        adj.setdefault(s, []).append(d)
    return adj


def generate_episode(rng: random.Random, K: int, h_lo: int = 1, h_hi: int = 8, max_nodes: int = 28,
                     p_chain: float = 0.85, policy: str = "random") -> dict[str, Any]:
    """One episode of ``K`` pages. ``policy`` picks which pending reached exit feeds a
    reached region: ``random`` or ``deepest`` (longest chains, for span extrapolation)."""
    if policy not in ("random", "deepest"):
        raise ValueError(policy)
    if 2 * (h_hi + 1) > max_nodes:
        raise ValueError(f"two regions of depth {h_hi} need {2 * (h_hi + 1)} > {max_nodes} nodes")
    nxt = [0]

    def new() -> int:
        nxt[0] += 1
        return nxt[0] - 1

    root = new()
    pend_r: list[tuple[int, int]] = []   # (exit gid, span of the region it will source)
    pend_u: list[int] = []
    origin: dict[int, int] = {}          # exit gid -> page it was created in
    pages = []
    for p in range(K):
        H = rng.randint(h_lo, h_hi)
        m = 3 if (3 * (H + 1) <= max_nodes - 1 and rng.random() < 0.4) else 2
        if p == 0:
            n_r = 1
        elif pend_r and rng.random() < p_chain:
            n_r = 2 if (m == 3 and len(pend_r) >= 2 and rng.random() < 0.25) else 1
        else:
            n_r = 0
        regions = []
        for r in range(m):
            if r < n_r:
                if p == 0:
                    src, span, kind = root, 0, "root"
                else:
                    i = (max(range(len(pend_r)), key=lambda j: (pend_r[j][1], j)) if policy == "deepest"
                         else rng.randrange(len(pend_r)))
                    src, span = pend_r.pop(i)
                    kind = "portal"
                regions.append({"source": src, "kind": kind, "reached": True, "span": span})
            else:
                if pend_u and rng.random() < P_UNREACHED_PORTAL:
                    src, kind = pend_u.pop(rng.randrange(len(pend_u))), "portal"
                else:
                    src, kind = new(), "fresh"
                regions.append({"source": src, "kind": kind, "reached": False, "span": None})
        rng.shuffle(regions)

        n_side = min(rng.randint(1, 3), max_nodes - m * (H + 1))
        lo = m * (H + 1) + n_side
        n_page = rng.randint(min(max(12, lo), max_nodes), max_nodes)
        sizes = [[1] * H for _ in range(m)]
        for _ in range(max(0, n_page - lo)):
            sizes[rng.randrange(m)][rng.randrange(H)] += 1
        for reg, sz in zip(regions, sizes):
            reg["layers"] = [[reg["source"]]] + [[new() for _ in range(k)] for k in sz]

        q = None
        r_idx = [i for i, g in enumerate(regions) if g["reached"]]
        u_idx = [i for i, g in enumerate(regions) if not g["reached"]]
        k_opt = 0
        if r_idx and u_idx:
            tr, nr = regions[rng.choice(r_idx)], regions[rng.choice(u_idx)]
            target, neg = rng.choice(tr["layers"][-1]), rng.choice(nr["layers"][-1])
            k_opt = min(len(tr["layers"][-2]), len(nr["layers"][-2]), rng.choice([1, 2, 2, 3]))
            opts = [target, neg]
            rng.shuffle(opts)
            q = {"target": target, "neg": neg, "options": opts, "label": opts.index(target),
                 "span": tr["span"], "hops": H, "pivot": tr["source"], "neg_source": nr["source"],
                 "neg_source_kind": nr["kind"]}
        opt_set = {q["target"], q["neg"]} if q else set()

        edges: set[tuple[int, int]] = set()
        for reg in regions:
            L = reg["layers"]
            for k in range(1, H + 1):
                for node in L[k]:
                    kk = k_opt if node in opt_set else (1 if (len(L[k - 1]) == 1 or rng.random() < 0.55) else 2)
                    for par in rng.sample(L[k - 1], kk):
                        edges.add((par, node))
        for reg in regions:
            cand = [v for k in range(1, H + 1) for v in reg["layers"][k] if v not in opt_set]
            if not cand:                       # H = 1 and the only layer-1 node is an option
                v = new()
                reg["layers"][1].append(v)
                edges.add((reg["source"], v))
                cand = [v]
            reg["exits"] = rng.sample(cand, min(len(cand), rng.choice([1, 1, 2])))
            for e in reg["exits"]:
                origin[e] = p
                if reg["reached"]:
                    pend_r.append((e, reg["span"] + 1))
                else:
                    pend_u.append(e)
        side_targets = [v for reg in regions for k in range(1, H + 1) for v in reg["layers"][k] if v not in opt_set]
        sides = []
        for _ in range(max(0, n_side)):
            s = new()
            sides.append(s)
            for v in rng.sample(side_targets, min(len(side_targets), rng.choice([1, 2]))):
                edges.add((s, v))

        ents = [v for reg in regions for layer in reg["layers"] for v in layer] + sides
        rng.shuffle(ents)
        edge_list = [list(e) for e in edges]
        rng.shuffle(edge_list)
        if q:
            q["pivot_age"] = p - origin.get(q["pivot"], p)
        pages.append({"entities": ents, "edges": edge_list, "root": root if p == 0 else None,
                      "question": q, "hops": H, "sides": sides,
                      "regions": [{"source": g["source"], "kind": g["kind"], "reached": g["reached"],
                                   "span": g["span"], "exits": g["exits"],
                                   "nodes": [v for layer in g["layers"] for v in layer]} for g in regions]})
    ep = {"K": K, "n_entities": nxt[0], "root": root, "pages": pages}
    validate_episode(ep)
    return ep


def validate_episode(ep: dict[str, Any]) -> None:
    """Raise :class:`PagedGenerationError` if any structural invariant fails."""
    all_edges = [tuple(e) for pg in ep["pages"] for e in pg["edges"]]
    if len(set(all_edges)) != len(all_edges):
        raise PagedGenerationError("duplicate edges")
    n = ep["n_entities"]
    adj = _adj(all_edges)
    indeg = [0] * n
    for _, d in all_edges:
        indeg[d] += 1
    deg, seen = indeg[:], 0
    q = deque(i for i in range(n) if deg[i] == 0)
    while q:
        u = q.popleft()
        seen += 1
        for v in adj.get(u, ()):
            deg[v] -= 1
            if deg[v] == 0:
                q.append(v)
    if seen != n:
        raise PagedGenerationError("cycle")
    reach = _bfs(adj, [ep["root"]])
    first_seen: dict[int, int] = {}
    as_source: dict[int, int] = {}
    for p, pg in enumerate(ep["pages"]):
        if not (2 <= len(pg["entities"]) <= MAX_PAGE_NODES) or len(set(pg["entities"])) != len(pg["entities"]):
            raise PagedGenerationError(f"page {p}: bad entity list ({len(pg['entities'])})")
        ents = set(pg["entities"])
        if any(s not in ents or d not in ents for s, d in pg["edges"]):
            raise PagedGenerationError(f"page {p}: edge leaves the page")
        local_in = {d for _, d in pg["edges"]}
        for g in pg["regions"]:
            if g["source"] in local_in:
                raise PagedGenerationError(f"page {p}: region source has a parent in its own page")
            if any((v in reach) != g["reached"] for v in g["nodes"]):
                raise PagedGenerationError(f"page {p}: region reach flag disagrees with global BFS")
            if g["kind"] == "portal":
                if as_source.setdefault(g["source"], p) != p or first_seen.get(g["source"], p) >= p:
                    raise PagedGenerationError(f"page {p}: portal reused or not from an earlier page")
        if any(s in reach for s in pg["sides"]):
            raise PagedGenerationError(f"page {p}: side source reached")
        for v in ents:
            first_seen.setdefault(v, p)
            if v in first_seen and first_seen[v] != p and as_source.get(v) != p:
                raise PagedGenerationError(f"page {p}: entity {v} reappears without being a region source")
        qq = pg["question"]
        if qq:
            page_adj = _adj(pg["edges"])
            if _bfs(page_adj, [qq["pivot"]]).get(qq["target"]) != pg["hops"]:
                raise PagedGenerationError(f"page {p}: target not at {pg['hops']} hops from its region source")
            if qq["target"] not in reach or qq["neg"] in reach:
                raise PagedGenerationError(f"page {p}: option reachability wrong")
            if page_adj.get(qq["target"]) or page_adj.get(qq["neg"]) or adj.get(qq["target"]) or adj.get(qq["neg"]):
                raise PagedGenerationError(f"page {p}: options must be sinks")
            if indeg[qq["target"]] != indeg[qq["neg"]]:
                raise PagedGenerationError(f"page {p}: options must have equal in-degree")
            if (qq["span"] == 0) != (qq["pivot"] == ep["root"]):
                raise PagedGenerationError(f"page {p}: span 0 must be the root's region")
            qq["total_hops"] = reach[qq["target"]]


def generate_split(n: int, seed: int | str, k_lo: int, k_hi: int, **kw) -> list[dict[str, Any]]:
    """``n`` episodes, deterministic in the arguments. ``policy='mixed'`` alternates."""
    rng = random.Random(f"prosqa_paged|{seed}|{k_lo}|{k_hi}|{sorted(kw.items())}")
    policy = kw.pop("policy", "random")
    out = []
    for i in range(n):
        pol = ("random", "deepest")[i % 2] if policy == "mixed" else policy
        ep = generate_episode(rng, rng.randint(k_lo, k_hi), policy=pol, **kw)
        ep["id"] = i
        out.append(ep)
    return out


def from_official(ex: dict[str, Any]) -> dict[str, Any]:
    """A single-page episode from one official-format ProsQA example (K = 1 anchor)."""
    n = len(ex["idx_to_symbol"])
    sym = ex["idx_to_symbol"]
    m = re.search(r"Is \S+ an? (\S+) or (\S+)\?\s*$", ex["question"])
    first = m.group(1) if m else sym[ex["target"]]
    opts = [ex["target"], ex["neg_target"]] if first == sym[ex["target"]] else [ex["neg_target"], ex["target"]]
    q = {"target": ex["target"], "neg": ex["neg_target"], "options": opts, "label": opts.index(ex["target"]),
         "span": 0, "hops": len(ex["steps"]), "pivot": ex["root"], "neg_source": -1, "neg_source_kind": "none",
         "pivot_age": 0, "total_hops": len(ex["steps"])}
    return {"K": 1, "n_entities": n, "root": ex["root"],
            "pages": [{"entities": list(range(n)), "edges": [list(e) for e in ex["edges"]], "root": ex["root"],
                       "question": q, "hops": len(ex["steps"]), "sides": [], "regions": []}]}


# ---- oracles ---------------------------------------------------------------------------
def oracle_stream(ep: dict[str, Any], cap: int | None = None, memory: bool = True) -> list[tuple[int, float]]:
    """BFS per page plus a set of reached entity ids carried across pages.

    ``memory=False``: nothing is carried. ``cap``: the set keeps only the ``cap`` most
    recently written entities. Returns ``(span, credit)`` per question; when the oracle
    cannot separate the options the credit is 0.5 (a coin flip)."""
    mem: OrderedDict[int, None] = OrderedDict()
    out = []
    for pg in ep["pages"]:
        starts = [v for v in pg["entities"] if v in mem]
        if pg["root"] is not None:
            starts.append(pg["root"])
        got = _bfs(_adj(pg["edges"]), starts)
        if memory:
            for v in pg["entities"]:           # page order: deterministic write order
                if v in got:
                    mem[v] = None
                    mem.move_to_end(v)
            while cap is not None and len(mem) > cap:
                mem.popitem(last=False)
        q = pg["question"]
        if q:
            t, ng = q["target"] in got, q["neg"] in got
            out.append((q["span"], 1.0 if (t and not ng) else 0.0 if (ng and not t) else 0.5))
    return out


def capacity_prediction(ep: dict[str, Any], cap: int) -> list[tuple[int, float]]:
    """Independent prediction of the capped oracle: a question is answered iff no portal
    on its chain was evicted, i.e. fewer than ``cap`` other reached entities were written
    between a portal's last write and the page that needs it (LRU over reached writes)."""
    adj = _adj([e for pg in ep["pages"] for e in pg["edges"]])
    reach = set(_bfs(adj, [ep["root"]]))
    writes = [[v for v in pg["entities"] if v in reach] for pg in ep["pages"]]
    src_page = {g["source"]: p for p, pg in enumerate(ep["pages"]) for g in pg["regions"]}
    made_in = {e: (p, g["source"]) for p, pg in enumerate(ep["pages"]) for g in pg["regions"] for e in g["exits"]}
    alive: dict[int, bool] = {ep["root"]: True}

    def ok(portal: int) -> bool:               # is the portal's record correct when its page needs it?
        if portal in alive:
            return alive[portal]
        p0, parent = made_in[portal]
        p1 = src_page[portal]
        later = {v for v in writes[p0][writes[p0].index(portal) + 1:]}
        for p in range(p0 + 1, p1):
            later.update(writes[p])
        alive[portal] = ok(parent) and len(later) < cap
        return alive[portal]

    return [(pg["question"]["span"], 1.0 if ok(pg["question"]["pivot"]) else 0.5)
            for pg in ep["pages"] if pg["question"]]


# ---- rule-based leakage probes -----------------------------------------------------------
def probe_features(ep: dict[str, Any]) -> list[dict[str, Any]]:
    """Per question: features of the target's and the negative option's side that a model
    could see. ``mem_*`` features need the store (and are not visible without it)."""
    out = []
    origin = {e: p for p, pg in enumerate(ep["pages"]) for g in pg["regions"] for e in g["exits"]}
    for p, pg in enumerate(ep["pages"]):
        q = pg["question"]
        if not q:
            continue
        pos = {v: i for i, v in enumerate(pg["entities"])}
        indeg, outdeg = {}, {}
        for s, d in pg["edges"]:
            indeg[d] = indeg.get(d, 0) + 1
            outdeg[s] = outdeg.get(s, 0) + 1
        reg_of = {v: g for g in pg["regions"] for v in g["nodes"]}
        f = {}
        for name, opt in (("t", q["target"]), ("n", q["neg"])):
            g = reg_of[opt]
            nodes = set(g["nodes"])
            f[name] = {
                "option_indegree": indeg.get(opt, 0),
                "option_slot": pos[opt],
                "region_size": len(nodes),
                "region_edges": sum(1 for s, d in pg["edges"] if s in nodes and d in nodes),
                "region_side_in": sum(1 for s, d in pg["edges"] if s not in nodes and d in nodes),
                "region_last_layer": sum(1 for v in nodes if outdeg.get(v, 0) == 0),
                "source_outdegree": outdeg.get(g["source"], 0),
                "source_slot": pos[g["source"]],
                "mem_source_has_record": int(g["kind"] == "portal"),
                "mem_source_record_recency": -(p - origin[g["source"]]) if g["kind"] == "portal" else -10 ** 6,
            }
        out.append({"span": q["span"], "page": p, "target": f["t"], "neg": f["n"]})
    return out


def probe_scores(feats: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Accuracy of "pick the option with the larger feature" (ties count 0.5), per feature."""
    res = {}
    for name in (feats[0]["target"] if feats else {}):
        s = sum(1.0 if f["target"][name] > f["neg"][name] else 0.5 if f["target"][name] == f["neg"][name] else 0.0
                for f in feats)
        acc = s / len(feats)
        res[name] = {"acc_larger": acc, "n": len(feats), "abs_dev": abs(acc - 0.5),
                     "ci95": 1.96 * 0.5 / len(feats) ** 0.5}
    return res
