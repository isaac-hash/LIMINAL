"""Everyday-world reasoning tasks: typed relations, free-form answers.

A world holds a family (people with gender), places (towns > buildings > rooms), objects (some are
containers) and people's relative ages. A story states a sparse set of typed facts; a question asks
  kinship : "How is B related to A?"        -> one of KIN (composition of parent / spouse / sibling)
  town    : "Which town is X in?"           -> pointer to an entity (chain of in / carried_by / part_of)
  older   : "Is A older than B?"            -> yes / no (chain of older_than / younger_than)
Distractor facts (owns, likes) are added. Each question's `hops` is the shortest path, in the
undirected graph of stated facts of the relevant kinds, from the question's entity to the answer.
Names carry no information: entities are placed in random slots.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Any

KINDS = ["person", "object", "container", "room", "building", "town"]
GENDERS = ["none", "male", "female"]
RELS = ["parent_of", "spouse_of", "sibling_of", "in", "part_of", "carried_by", "owns", "likes",
        "older_than", "younger_than"]
KIN_TABLE = {  # (steps up from A, steps up from B) -> (male label, female label): what B is to A
    (1, 0): ("father", "mother"), (0, 1): ("son", "daughter"), (1, 1): ("brother", "sister"),
    (2, 0): ("grandfather", "grandmother"), (0, 2): ("grandson", "granddaughter"),
    (2, 1): ("uncle", "aunt"), (1, 2): ("nephew", "niece"), (2, 2): ("cousin", "cousin"),
    (3, 0): ("great-grandfather", "great-grandmother"), (0, 3): ("great-grandson", "great-granddaughter"),
}
KIN = sorted({x for v in KIN_TABLE.values() for x in v} | {"husband", "wife"})
CLASSES = KIN + ["yes", "no"]
QTYPES = ["kinship", "town", "older"]
KIN_RELS = {"parent_of", "spouse_of", "sibling_of"}
LOC_RELS = {"in", "part_of", "carried_by"}
AGE_RELS = {"older_than", "younger_than"}


def _family(rng: random.Random, max_people: int):
    people, parents, spouse, gen = [], {}, {}, {}

    def new(g, sex=None):
        i = len(people)
        people.append(sex or rng.choice(["male", "female"]))
        gen[i] = g
        parents[i] = []
        return i

    a, b = new(0, "male"), new(0, "female")
    spouse[a], spouse[b] = b, a
    frontier = [(a, b)]
    for g in (1, 2, 3):
        nxt = []
        for p, q in frontier:
            n_kids = rng.randint(1, 3) if g < 3 else 1
            for _ in range(n_kids):
                if len(people) >= max_people:
                    break
                c = new(g)
                parents[c] = [x for x in (p, q) if x is not None]
                if g < 3 and len(people) < max_people and rng.random() < (0.75 if g == 1 else 0.35):
                    s = new(g, "female" if people[c] == "male" else "male")
                    spouse[c], spouse[s] = s, c
                    nxt.append((c, s))
        frontier = nxt
        if not frontier:
            break
    return people, parents, spouse, gen


def _ancestors(i, parents):
    out, q = {i: 0}, deque([i])
    while q:
        x = q.popleft()
        for p in parents[x]:
            if p not in out:
                out[p] = out[x] + 1
                q.append(p)
    return out


def kinship(a, b, people, parents, spouse):
    """What b is to a, or None if outside the label set."""
    if spouse.get(a) == b:
        return "husband" if people[b] == "male" else "wife"
    A, B = _ancestors(a, parents), _ancestors(b, parents)
    common = [(A[c] + B[c], A[c], B[c]) for c in A if c in B]
    if not common or a == b:
        return None
    _, u, v = min(common)
    lab = KIN_TABLE.get((u, v))
    if lab is None:
        return None
    return lab[0] if people[b] == "male" else lab[1]


def _bfs_dist(adj, s, t):
    d, q = {s: 0}, deque([s])
    while q:
        x = q.popleft()
        if x == t:
            return d[x]
        for y in adj.get(x, ()):
            if y not in d:
                d[y] = d[x] + 1
                q.append(y)
    return None


def make_world(rng: random.Random, max_entities: int = 32) -> dict[str, Any]:
    people, parents, spouse, gen = _family(rng, rng.randint(8, 12))
    kinds = ["person"] * len(people)
    gender = list(people)
    facts = []  # (src, rel, dst)

    # Kinship facts: every couple; each child gets one stated parent, or a sibling link to an
    # earlier sibling whose own link is already stated.
    for x, y in spouse.items():
        if x < y:
            facts.append((x, "spouse_of", y) if rng.random() < 0.5 else (y, "spouse_of", x))
    by_parents = {}
    for c in range(len(people)):
        if parents[c]:
            by_parents.setdefault(tuple(parents[c]), []).append(c)
    for kids in by_parents.values():
        for k, c in enumerate(kids):
            if k > 0 and rng.random() < 0.35:
                s = rng.choice(kids[:k])
                facts.append((c, "sibling_of", s) if rng.random() < 0.5 else (s, "sibling_of", c))
            else:
                facts.append((rng.choice(parents[c]), "parent_of", c))

    def add(kind, g="none"):
        kinds.append(kind)
        gender.append(g)
        return len(kinds) - 1

    towns = [add("town") for _ in range(2)]
    rooms, buildings = [], []
    for t in towns:
        for _ in range(2):
            b = add("building")
            buildings.append(b)
            facts.append((b, "part_of", t))
            for _ in range(rng.choice((1, 2))):
                r = add("room")
                rooms.append(r)
                facts.append((r, "part_of", b))
    for p in range(len(people)):
        facts.append((p, "in", rng.choice(rooms if rng.random() < 0.7 else buildings)))
    n_obj = min(max_entities - len(kinds), rng.randint(3, 6))
    containers = []
    for _ in range(n_obj):
        if rng.random() < 0.3:
            o = add("container")
            containers.append(o)
        else:
            o = add("object")
        u = rng.random()
        others = [c for c in containers if c != o]
        if u < 0.35:
            facts.append((o, "carried_by", rng.randrange(len(people))))
        elif u < 0.55 and others:
            facts.append((o, "in", rng.choice(others)))
        else:
            facts.append((o, "in", rng.choice(rooms)))
        if rng.random() < 0.6:
            facts.append((rng.randrange(len(people)), "owns", o))
    for _ in range(rng.randint(2, 5)):
        a, b = rng.sample(range(len(people)), 2)
        facts.append((a, "likes", b))

    # Ages follow generations; state consecutive pairs of the age order.
    age = {p: 85 - 27 * gen[p] + rng.uniform(-9, 9) for p in range(len(people))}
    order = sorted(age, key=lambda p: -age[p])
    for x, y in zip(order, order[1:]):
        if rng.random() < 0.85:
            facts.append((x, "older_than", y) if rng.random() < 0.5 else (y, "younger_than", x))
    for _ in range(rng.randint(0, 2)):
        i, j = sorted(rng.sample(range(len(order)), 2))
        facts.append((order[i], "older_than", order[j]))
    return {"kinds": kinds, "gender": gender, "facts": facts, "parents": parents, "spouse": spouse,
            "people": people, "age": age, "towns": towns}


def _adj(facts, rels):
    adj = {}
    for s, r, d in facts:
        if r in rels:
            adj.setdefault(s, set()).add(d)
            adj.setdefault(d, set()).add(s)
    return adj


def _town_of(w, x):
    par = {}
    for s, r, d in w["facts"]:
        if r in LOC_RELS:
            par[s] = (d, r)
    hops, cur = 0, x
    while w["kinds"][cur] != "town":
        if cur in par:
            cur = par[cur][0]
        elif w["kinds"][cur] == "person":
            return None, None
        else:
            return None, None
        hops += 1
    return cur, hops


def _pick(items, rng, hop_pos):
    """Uniform over the hop counts present, then uniform within that hop count."""
    hs = sorted({it[hop_pos] for it in items})
    h = rng.choice(hs)
    return rng.choice([it for it in items if it[hop_pos] == h])


def make_question(w, rng, qtype, hop_range, balance_labels=False):
    lo, hi = hop_range
    n_people = len(w["people"])
    if qtype == "kinship":
        adj = _adj(w["facts"], KIN_RELS)
        pairs = []
        for a in range(n_people):
            for b in range(n_people):
                lab = kinship(a, b, w["people"], w["parents"], w["spouse"])
                if lab:
                    h = _bfs_dist(adj, a, b)
                    if h is not None and lo <= h <= hi:
                        pairs.append((a, b, lab, h))
        if not pairs:
            return None
        if balance_labels:  # a specific target label (str), chosen by the caller
            pairs = [p for p in pairs if p[2] == balance_labels]
            if not pairs:
                return None
        a, b, lab, h = _pick(pairs, rng, -1)
        aux = {}
        for x in range(n_people):
            lx = kinship(a, x, w["people"], w["parents"], w["spouse"])
            if lx:
                aux[x] = CLASSES.index(lx)
        return {"qtype": "kinship", "subj": a, "obj": b, "answer": ("class", CLASSES.index(lab)), "hops": h,
                "aux_kin": aux}
    if qtype == "town":
        cands = []
        for x, k in enumerate(w["kinds"]):
            if k in ("person", "object", "container"):
                t, h = _town_of(w, x)
                if t is not None and lo <= h <= hi:
                    cands.append((x, t, h))
        if not cands:
            return None
        x, t, h = _pick(cands, rng, -1)
        return {"qtype": "town", "subj": x, "obj": None, "answer": ("entity", t), "hops": h}
    adj = _adj(w["facts"], AGE_RELS)
    pairs = []
    for a in range(n_people):
        for b in range(n_people):
            if a != b:
                h = _bfs_dist(adj, a, b)
                if h is not None and lo <= h <= hi:
                    pairs.append((a, b, h))
    if not pairs:
        return None
    a, b, h = _pick(pairs, rng, -1)
    yes = w["age"][a] > w["age"][b]
    return {"qtype": "older", "subj": a, "obj": b, "answer": ("class", CLASSES.index("yes" if yes else "no")), "hops": h}


def generate(n: int, seed, hop_range=(1, 4), qtypes=QTYPES, max_entities: int = 32, balance_labels=False):
    """n examples, question types balanced in rotation; hops within hop_range (inclusive)."""
    rng = random.Random(f"everyday|{seed}|{hop_range}|{qtypes}")
    out = []
    while len(out) < n:
        qtype = qtypes[len(out) % len(qtypes)]
        target = KIN[rng.randrange(len(KIN))] if (balance_labels and qtype == "kinship") else False
        for _ in range(200 if target else 1):
            w = make_world(rng, max_entities)
            q = make_question(w, rng, qtype, hop_range, target)
            if q is not None:
                break
        if q is None:
            continue
        perm = list(range(max_entities))
        rng.shuffle(perm)
        out.append({**{k: w[k] for k in ("kinds", "gender", "facts")}, **q, "slot": perm[:len(w["kinds"])]})
    return out
