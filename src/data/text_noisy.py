"""Harder text for the confidence-edges pipeline (phase two): graph -> text -> classifier -> edges.

Each example is a ProsQA-style graph (``prosqa_synth``) rendered as sentences. Every
sentence mentions exactly two entities; the extractor's job is, for each ordered pair
(A, B) in a sentence, to say whether the text asserts "A is a B".

Sentence kinds
  isa       a true edge, in a plain or a *hedged* paraphrase ("Reportedly, all Xs are Ys.")
  retract   a false claim that is explicitly denied ("It is not true that every X is a Y.")
  distract  an unrelated relation or a negated one ("Every X likes a Y.", "Some Xs are not Ys.")

Template groups (to measure generalisation to unseen phrasing)
  train     used for classifier training and LIMINAL training texts
  heldA     never used in training; used for calibration / LIMINAL validation texts
  heldB     never used in training or calibration; used only in the test texts

Entity linking is assumed (oracle): every mention carries its node id, and the classifier
sees the entities masked as "X" / "Y" (the ordered pair) and "Z" (other). Names therefore
carry no information, and the difficulty is in the phrasing.
"""

from __future__ import annotations

import random
import re
from collections import deque
from typing import Any

from src.data.prosqa_synth import generate_example
from src.data.prosqa_text import POOLS, article, plural, pool_for_split, sentence_case

ISA = {
    "train": ["Every {X} is {aY}.", "All {Xs} are {Ys}.", "Any {X} is also {aY}.", "{Xs} are always {Ys}.",
              "Each {X} is {aY}.", "Every single {X} counts as {aY}.", "If something is {aX}, then it is {aY}.",
              "Whatever is {aX} is {aY}.", "The {Ys} include every {X}.", "Every {X} belongs to the {Ys}.",
              "It is generally accepted that every {X} is {aY}.", "Reportedly, all {Xs} are {Ys}."],
    "heldA": ["{Xs} are, without exception, {Ys}.", "Every {X} is classified as {aY}.",
              "Experts agree that every {X} is {aY}.", "{Xs} fall under the {Ys}."],
    "heldB": ["The {Ys} contain all {Xs}.", "Among the {Ys} is every {X}.", "By all accounts, {Xs} are {Ys}.",
              "There is no {X} that is not {aY}.", "Any given {X} is necessarily {aY}."],
}
PERSON = {
    "train": ["{P} is {aY}.", "{P} happens to be {aY}.", "{P} is one of the {Ys}.", "We know that {P} is {aY}."],
    "heldA": ["{P} is known to be {aY}."],
    "heldB": ["One of the {Ys} is {P}.", "{P} qualifies as {aY}."],
}
RETRACT = {
    "train": ["It is not true that every {X} is {aY}.", "Some claimed every {X} is {aY}, but that was wrong.",
              "No {X} is {aY}."],
    "heldA": ["Contrary to rumour, {Xs} are not {Ys}."],
    "heldB": ["The idea that every {X} is {aY} has been disproved.", "Not a single {X} is {aY}."],
}
DISTRACT = {
    "train": ["Every {X} likes {aY}.", "Every {X} is afraid of {aY}.", "Some {Xs} are not {Ys}.",
              "Each {X} wants to meet {aY}."],
    "heldA": ["Every {X} admires {aY}."],
    "heldB": ["Most {Xs} have never seen {aY}.", "Every {X} is taller than {aY}."],
}
FILLERS = ["As everyone knows, ", "Note that ", "Apparently, "]

# --- Casual speech (exp/confidence-edges, follow-up H). Same three template groups. -------
C_ISA = {
    "train": ["yeah every {X} is {aY}", "so basically all {Xs} are {Ys}", "pretty sure any {X} is {aY} too",
              "{Xs}? yeah they're {Ys}", "fun fact, every {X} counts as {aY} lol",
              "ok so {Xs} are always {Ys}, right", "trust me, each {X} is {aY}",
              "every {X} is {aY}, no doubt about it", "all {Xs} are {Ys} tbh", "honestly every single {X} is {aY}",
              "if it's {aX} it's {aY}, simple as that", "{Ys} include every {X} btw",
              "my teacher said all {Xs} are {Ys} and she's right", "lol yes, {Xs} are {Ys}",
              "remember: every {X} = {aY}", "{aX}? that's {aY} for sure"],
    "heldA": ["ngl every {X} is {aY}", "all {Xs} r {Ys}", "bro every {X} is literally {aY}",
              "turns out {Xs} are {Ys} after all", "yep, {Xs} fall into the {Ys} bucket"],
    "heldB": ["wait so every {X} is {aY}?? yes it is", "{Ys} - that's what {Xs} are",
              "no joke, every {X} ends up being {aY}", "if u got {aX} u got {aY}",
              "{Xs} are {Ys}, end of story", "lowkey every {X} is {aY}"],
}
C_PERSON = {
    "train": ["{P}'s {aY}", "{P} is {aY} lol", "yeah {P} is one of the {Ys}", "{P}? def {aY}"],
    "heldA": ["{P} is lowkey {aY}"],
    "heldB": ["fun fact {P} is {aY}", "{P} = {aY}"],
}
C_RETRACT = {
    "train": ["nah, {Xs} aren't {Ys}", "people say every {X} is {aY} but nope", "no way {aX} is {aY}",
              "{Xs} are {Ys}? lol no"],
    "heldA": ["hard disagree that {Xs} are {Ys}"],
    "heldB": ["ppl keep saying {Xs} are {Ys}, they're wrong", "{Xs} aren't {Ys}, never were"],
}
C_DISTRACT = {
    "train": ["every {X} kinda likes {aY}", "{Xs} hate {Ys} lol", "some {Xs} aren't {Ys} tho",
              "each {X} wants to meet {aY}"],
    "heldA": ["every {X} is obsessed with {aY}"],
    "heldB": ["{Xs} are scared of {Ys} ngl", "every {X} is bigger than {aY}"],
}
STYLES = {"formal": (ISA, PERSON, RETRACT, DISTRACT), "casual": (C_ISA, C_PERSON, C_RETRACT, C_DISTRACT)}


def _fill(t: str, X: str, Y: str) -> str:
    return (t.replace("{aX}", article(X)).replace("{aY}", article(Y)).replace("{Xs}", plural(X))
            .replace("{Ys}", plural(Y)).replace("{X}", X).replace("{Y}", Y).replace("{P}", X))


def _reach(n, edges, src):
    adj = {}
    for s, d in edges:
        adj.setdefault(s, []).append(d)
    seen, q = {src}, deque([src])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def _pick(groups: tuple[str, ...], bank: dict, rng: random.Random, p_held: float) -> tuple[str, str]:
    held = [g for g in groups if g != "train"]
    g = rng.choice(held) if held and rng.random() < p_held else "train"
    return g, rng.choice(bank[g])


def render_example(ex: dict[str, Any], rng: random.Random, groups: tuple[str, ...] = ("train",),
                   p_held: float = 0.5, pool: str = "train", retract_frac: float = 0.15,
                   distract_frac: float = 0.3, style: str = "formal") -> dict[str, Any]:
    isa_b, per_b, ret_b, dis_b = STYLES[style]
    n = len(ex["idx_to_symbol"])
    edges = [tuple(e) for e in ex["edges"]]
    root, target, neg = ex["root"], ex["target"], ex["neg_target"]
    persons = {root}
    concepts = [i for i in range(n) if i not in persons]
    pools = POOLS[pool]
    names = [""] * n
    names[root] = rng.choice(pools["person"])
    for i, w in zip(concepts, rng.sample(pools["concept"], len(concepts))):
        names[i] = w
    sents = []
    for s, d in edges:
        bank = per_b if s in persons else isa_b
        g, t = _pick(groups, bank, rng, p_held)
        sents.append({"text": _fill(t, names[s], names[d]), "nodes": (s, d), "edge": (s, d), "kind": "isa",
                      "group": g, "template": t})
    reach = {i: _reach(n, edges, i) for i in range(n)}
    banned = {root, target, neg}
    for kind, bank, frac in (("retract", ret_b, retract_frac), ("distract", dis_b, distract_frac)):
        k, tries = max(1, round(frac * len(edges))), 0
        while k > 0 and tries < 1000:
            tries += 1
            x, y = rng.sample(concepts, 2)
            # Denied or unrelated claims never touch the question entities and never sit on a
            # real path, so they cannot leak the answer.
            if x in banned or y in banned or y in reach[x] or (x, y) in edges:
                continue
            g, t = _pick(groups, bank, rng, p_held)
            sents.append({"text": _fill(t, names[x], names[y]), "nodes": (x, y), "edge": None, "kind": kind,
                          "group": g, "template": t})
            k -= 1
    for s in sents:
        if style == "casual":
            # Casual surface noise: mostly no capitals, sometimes trailing punctuation or emphasis.
            if rng.random() < 0.3:
                s["text"] = sentence_case(s["text"])
            if rng.random() < 0.2:
                s["text"] += rng.choice([".", "!", "!!", " :)", "..."])
            continue
        if rng.random() < 0.15:
            s["text"] = rng.choice(FILLERS) + s["text"][:1].lower() + s["text"][1:]
        s["text"] = sentence_case(s["text"])
        if rng.random() < 0.1:
            s["text"] = s["text"].lower()
    rng.shuffle(sents)
    return {"num_nodes": n, "names": names, "true_edges": edges, "root": root, "target": target, "neg": neg,
            "hops": None, "sentences": sents}


def masked_pairs(r: dict[str, Any]) -> list[dict[str, Any]]:
    """Both ordered pairs of every sentence, entities masked: X = candidate source, Y = target."""
    out = []
    for si, s in enumerate(r["sentences"]):
        a, b = s["nodes"]
        for src, dst in ((a, b), (b, a)):
            txt = s["text"]
            # Mask whole words only (case-insensitive); plural forms first.
            for node, tag in ((src, "X"), (dst, "Y")):
                nm = r["names"][node]
                for form, rep in ((plural(nm), tag + "s"), (nm, tag)):
                    txt = re.sub(r"\b" + re.escape(form) + r"\b", rep, txt, flags=re.IGNORECASE)
            out.append({"sent": si, "src": src, "dst": dst, "text": txt, "template": s["template"],
                        "label": int(s["edge"] == (src, dst)), "group": s["group"], "kind": s["kind"]})
    return out


def generate_text_split(n: int, seed: int, groups: tuple[str, ...], p_held: float, pool: str,
                        hops_range=(3, 6), nodes_range=(16, 24), style: str = "formal",
                        **render_kw) -> list[dict[str, Any]]:
    key = f"text_noisy|{seed}|{groups}|{p_held}|{pool}" + ("" if style == "formal" else f"|{style}")
    rng = random.Random(key)
    out = []
    for _ in range(n):
        h = rng.randint(*hops_range)
        nn_ = rng.randint(max(nodes_range[0], 2 * (h + 1)), nodes_range[1])
        ex = generate_example(h, nn_, rng)
        r = render_example(ex, rng, groups, p_held, pool, style=style, **render_kw)
        r["hops"] = h
        out.append(r)
    return out


def to_raw(r: dict[str, Any], probs: dict[tuple[int, int, int], float], floor: float = 0.02) -> dict[str, Any]:
    """Classifier output -> the ``raw`` format of prosqa_noisy (mentions with confidences).

    ``probs[(sent, src, dst)]`` = calibrated P(src is a dst | sentence). Mentions below
    ``floor`` are dropped (they are almost surely not edges and only add compute).
    """
    true = set(r["true_edges"])
    mentions = [(s, d, min(0.99, max(0.01, p)), (s, d) in true) for (si, s, d), p in probs.items() if p >= floor]
    return {"num_nodes": r["num_nodes"], "hops": r["hops"], "true_edges": list(r["true_edges"]),
            "mentions": mentions, "root": r["root"], "target": r["target"], "neg": r["neg"], "ext": {}}
