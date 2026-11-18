"""Stage 6 text renderer: ProsQA graphs -> text at levels T0 / T1 / T1-held / T2 / T3.

See results/official/stage6_learn_graph/PROPOSAL.md, section 2.

A ProsQA example (official or ``prosqa_synth``) is a graph: ``edges`` [s, d] mean
"s is a d"; ``root`` is a person; ``target`` is reachable from it, ``neg_target`` is not.
:func:`render` turns it into text at one level and returns the text together with
gold structure (which sentence encodes which edge), so data checks and graph-quality
metrics never have to re-parse the text.

Levels
  T0       the original question text, verbatim (original names, original order)
  T1       paraphrased: 12 training "is a" templates (4 with reversed argument
           order), 6 person templates, 3 question templates, plural forms,
           shuffled sentence order, names drawn from a per-split pool
  T1held   T1, but every edge uses one of the held-out templates (never in training)
  T2       T1 + distractor relations that must NOT become edges (~30% extra sentences)
  T3       T2 + surface noise: edit-distance-1 typos in ~5% of entity mentions,
           occasional lower-casing and filler prefixes

Name pools: training splits draw names from the ``train`` pools; valid, test and the
harder grid draw from the disjoint ``eval`` pools.

Distractors never leak the answer: negated distractors ("Some Xs are not Ys",
"No X is mistaken for a Y") never mention the root or either option, and are only
placed between pairs with no path X -> Y; the other distractor relations pick entities
uniformly, independent of reachability.
"""
from __future__ import annotations

import random
import re
from collections import deque
from typing import Any

LEVELS = ("T0", "T1", "T1held", "T2", "T3")

# "is a" templates. {X}/{Xs} = subcategory (edge source), {Y}/{Ys} = category (edge target).
# ``rev`` marks templates whose surface order is Y before X.
ISA_TRAIN = [
    dict(t="Every {X} is {aY}.", rev=False),
    dict(t="All {Xs} are {Ys}.", rev=False),
    dict(t="Any {X} is also {aY}.", rev=False),
    dict(t="{Xs} are always {Ys}.", rev=False),
    dict(t="Each {X} is {aY}.", rev=False),
    dict(t="Every single {X} counts as {aY}.", rev=False),
    dict(t="If something is {aX}, then it is {aY}.", rev=False),
    dict(t="Whatever is {aX} is {aY}.", rev=False),
    dict(t="The {Ys} include every {X}.", rev=True),
    dict(t="Being {aY} follows from being {aX}.", rev=True),
    dict(t="Every {X} belongs to the {Ys}.", rev=False),
    dict(t="{AY} is what every {X} is.", rev=True),
    dict(t="The category of {Ys} covers all {Xs}.", rev=True),
]
ISA_HELD = [
    dict(t="{Xs} are, without exception, {Ys}.", rev=False),
    dict(t="Every {X} is classified as {aY}.", rev=False),
    dict(t="The {Ys} contain all {Xs}.", rev=True),
    dict(t="Among the {Ys} is every {X}.", rev=True),
]
PERSON_TRAIN = [
    dict(t="{P} is {aY}.", rev=False),
    dict(t="{P} happens to be {aY}.", rev=False),
    dict(t="{P} is one of the {Ys}.", rev=False),
    dict(t="We know that {P} is {aY}.", rev=False),
    dict(t="{P} counts as {aY}.", rev=False),
    dict(t="{AY} is what {P} is.", rev=True),
]
PERSON_HELD = [
    dict(t="{P} is known to be {aY}.", rev=False),
    dict(t="One of the {Ys} is {P}.", rev=True),
]
QUESTION_T0 = "Is {P} {aA} or {B}?"
QUESTIONS = ["Is {P} {aA} or {aB}?", "Which is {P}: {aA} or {aB}?", "Is {P} {aA}, or is {P} {aB}?"]

# Distractor relations: (template, negated). Negated ones get the no-path / no-root /
# no-option restriction described in the module docstring.
DISTRACT_CONCEPT = [
    ("Every {X} likes {aY}.", False),
    ("Every {X} is afraid of {aY}.", False),
    ("Each {X} wants to meet {aY}.", False),
    ("No {X} is mistaken for {aY}.", True),
    ("Some {Xs} are not {Ys}.", True),
]
DISTRACT_PERSON = [
    ("{P} has heard of {aY}.", False),
    ("{P} once painted {aY}.", False),
    ("{P} dreams about {Ys}.", False),
]
FILLERS = ["As everyone knows, ", "It is said that ", "Note that ", "Apparently, "]
DISTRACTOR_FRAC = 0.3
TYPO_RATE = 0.05
LOWER_RATE = 0.10
FILLER_RATE = 0.15

# --------------------------------------------------------------------------- name pools

_ONSETS = ["b", "br", "d", "dr", "f", "fl", "g", "gr", "j", "k", "kl", "l", "m", "n", "p", "pl",
           "qu", "r", "s", "sk", "sl", "sn", "st", "t", "tr", "v", "w", "y", "z", "zh"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ee", "oo", "ou", "y"]
_CODAS = ["", "b", "d", "g", "k", "l", "m", "n", "p", "r", "rk", "lm", "mp", "nt", "st"]
_SUFFIX = ["pus", "rax", "mon", "tel", "vin", "dor", "lix", "nop"]
_PEOPLE = ["Abby", "Ada", "Alan", "Alba", "Alex", "Amir", "Anna", "Ari", "Ben", "Bob", "Cara",
           "Carl", "Cleo", "Dana", "Dev", "Dora", "Eli", "Emma", "Eva", "Fae", "Finn", "Gail",
           "Gus", "Hana", "Hugo", "Ida", "Igor", "Ivy", "Jack", "Jade", "Joe", "June", "Kai",
           "Kim", "Leo", "Lena", "Liam", "Lily", "Luca", "Mae", "Max", "Mia", "Nia", "Nico",
           "Noah", "Nora", "Omar", "Otto", "Pia", "Polly", "Quinn", "Ravi", "Rex", "Rosa",
           "Ruby", "Sam", "Sara", "Seth", "Tara", "Theo", "Tom", "Uma", "Vera", "Wade", "Wren",
           "Xena", "Yara", "Yuri", "Zane", "Zoe"]
POOL_SEED = 20261115
N_TRAIN_NAMES, N_EVAL_NAMES = 2000, 1000


def _make_pools() -> dict[str, dict[str, list[str]]]:
    rng = random.Random(POOL_SEED)
    words: set[str] = set()
    while len(words) < N_TRAIN_NAMES + N_EVAL_NAMES:
        w = rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
        if rng.random() < 0.5:
            w += rng.choice(_VOWELS[:5]) + rng.choice(_CODAS)
        words.add(w + rng.choice(_SUFFIX))
    words_l = sorted(words)
    rng.shuffle(words_l)
    people = sorted(_PEOPLE)
    rng.shuffle(people)
    k = len(people) * 2 // 3
    return {"train": {"concept": words_l[:N_TRAIN_NAMES], "person": people[:k]},
            "eval": {"concept": words_l[N_TRAIN_NAMES:], "person": people[k:]}}


POOLS = _make_pools()


def pool_for_split(split: str) -> str:
    return "train" if split == "train" else "eval"


# --------------------------------------------------------------------------- word forms

def plural(w: str) -> str:
    if w.endswith(("s", "x", "z", "sh", "ch")):
        return w + "es"
    if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def article(w: str) -> str:
    return ("an " if w[:1].lower() in "aeiou" else "a ") + w


def _fill(template: str, **names: str) -> str:
    """Fill {X}, {Xs} (plural), {aX} (with article) and {AX} (capitalised article)."""
    forms = {}
    for key, w in names.items():
        forms[key] = w
        forms[key + "s"] = plural(w)
        forms["a" + key] = article(w)
        forms["A" + key] = article(w)[0].upper() + article(w)[1:]
    return template.format(**forms)


def sentence_case(s: str) -> str:
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------- graph helpers

def reachable(n: int, edges: list[list[int]], src: int) -> set[int]:
    adj: dict[int, list[int]] = {}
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


def is_person(symbol: str) -> bool:
    return symbol[:1].isupper()


# --------------------------------------------------------------------------- noise

def typo(word: str, rng: random.Random, avoid: set[str]) -> str:
    """Edit-distance-1 change that keeps the first character.

    ``avoid`` holds the surface forms (lower case) of every *other* entity; the typo
    must not be within edit distance 1 of any of them, so it stays unambiguous."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    for _ in range(20):
        i = rng.randrange(1, len(word))
        op = rng.choice(("sub", "del", "ins", "swap"))
        if op == "sub":
            w = word[:i] + rng.choice(letters) + word[i + 1:]
        elif op == "del" and len(word) > 3:
            w = word[:i] + word[i + 1:]
        elif op == "ins":
            w = word[:i] + rng.choice(letters) + word[i:]
        elif op == "swap" and i < len(word) - 1:
            w = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        else:
            continue
        if w != word and not any(edit1(w.lower(), f) for f in avoid):
            return w
    return word


# --------------------------------------------------------------------------- rendering

def render(ex: dict[str, Any], level: str, rng: random.Random, pool: str = "eval") -> dict[str, Any]:
    """Render one ProsQA-format example at ``level``.

    Returns a dict with ``text`` (facts + question), ``question`` (the question
    sentence), ``options`` [A, B] as names, ``label`` (index of the correct option),
    ``names`` (renamed symbols, aligned with node ids), ``edges``, ``root``, ``target``,
    ``neg_target``, ``sentences`` (one dict per sentence: ``text``, ``kind`` in
    {isa, distractor}, ``edge`` [s, d] or None, ``template``) and ``steps`` (the
    rendered proof-path sentences, clean, in proof order).
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    n = len(ex["idx_to_symbol"])
    edges = [list(e) for e in ex["edges"]]
    root, target, neg = ex["root"], ex["target"], ex["neg_target"]

    if level == "T0":
        q = ex["question"]
        facts_text, qtext = q.rsplit(". ", 1)
        qtext = qtext.strip()
        m = re.match(r"Is (\S+) a (\S+) or (\S+)\?$", qtext)
        if not m:
            raise ValueError(f"unexpected T0 question: {qtext!r}")
        sym = ex["idx_to_symbol"]
        a, b = m.group(2), m.group(3)
        label = 0 if a == sym[target] else 1
        sents = [s.strip() + "." for s in (facts_text + ".").split(".") if s.strip()]
        gold = {}
        for s, d in edges:
            gold[(f"Every {sym[s]} is a {sym[d]}." if not is_person(sym[s]) else f"{sym[s]} is a {sym[d]}.")] = [s, d]
        sentences = [{"text": t, "kind": "isa", "edge": gold[t], "template": "T0"} for t in sents]
        if len(sentences) != len(edges):
            raise ValueError("T0 sentence count != edge count")
        steps = list(ex.get("steps", []))
        return {"level": level, "text": q, "question": qtext, "options": [a, b], "label": label,
                "names": list(sym), "edges": edges, "root": root, "target": target, "neg_target": neg,
                "sentences": sentences, "steps": steps}

    # ---- rename
    pools = POOLS[pool]
    persons = [i for i in range(n) if is_person(ex["idx_to_symbol"][i])]
    concepts = [i for i in range(n) if i not in persons]
    if len(persons) > len(pools["person"]):
        raise ValueError("person pool too small")
    names = [""] * n
    for i, w in zip(persons, rng.sample(pools["person"], len(persons))):
        names[i] = w
    for i, w in zip(concepts, rng.sample(pools["concept"], len(concepts))):
        names[i] = w

    isa_t = ISA_HELD if level == "T1held" else ISA_TRAIN
    per_t = PERSON_HELD if level == "T1held" else PERSON_TRAIN

    sentences = []
    edge_sentence = {}
    for s, d in edges:
        if s in persons:
            k = rng.randrange(len(per_t))
            text = sentence_case(_fill(per_t[k]["t"], P=names[s], Y=names[d]))
            tid = ("Ph" if level == "T1held" else "P") + str(k)
        else:
            k = rng.randrange(len(isa_t))
            text = sentence_case(_fill(isa_t[k]["t"], X=names[s], Y=names[d]))
            tid = ("Ih" if level == "T1held" else "I") + str(k)
        sent = {"text": text, "kind": "isa", "edge": [s, d], "template": tid}
        sentences.append(sent)
        edge_sentence[(s, d)] = text

    if level in ("T2", "T3"):
        reach_from = {i: reachable(n, edges, i) for i in range(n)}
        banned = {root, target, neg}
        n_extra = max(1, round(DISTRACTOR_FRAC * len(edges)))
        tries = 0
        while n_extra > 0 and tries < 1000:
            tries += 1
            if persons and rng.random() < 0.25:
                t, negated = rng.choice(DISTRACT_PERSON)
                p, y = rng.choice(persons), rng.choice(concepts)
                text = sentence_case(_fill(t, P=names[p], Y=names[y]))
                ents = [p, y]
            else:
                t, negated = rng.choice(DISTRACT_CONCEPT)
                x, y = rng.sample(concepts, 2)
                if negated and (x in banned or y in banned or y in reach_from[x]):
                    continue
                text = sentence_case(_fill(t, X=names[x], Y=names[y]))
                ents = [x, y]
            sentences.append({"text": text, "kind": "distractor", "edge": None, "template": t,
                              "entities": ents})
            n_extra -= 1

    rng.shuffle(sentences)

    if level == "T3":
        forms = {}                                   # surface form -> node id
        for i, w in enumerate(names):
            forms[w] = i
            forms[plural(w)] = i
        all_forms = {f.lower() for f in forms}
        for sent in sentences:
            out, typos = [], {}
            for tok in re.split(r"([A-Za-z]+)", sent["text"]):
                if tok in forms and rng.random() < TYPO_RATE:
                    avoid = {f.lower() for f, i in forms.items() if i != forms[tok]}
                    new = typo(tok, rng, avoid)
                    if new.lower() not in all_forms:      # e.g. not "Xs" -> "X" of the same entity
                        typos[new] = forms[tok]
                        tok = new
                out.append(tok)
            t = "".join(out)
            if rng.random() < FILLER_RATE:
                first = re.match(r"[A-Za-z]+", t).group(0)
                t = rng.choice(FILLERS) + (t if first in forms and is_person(first) else t[:1].lower() + t[1:])
            if rng.random() < LOWER_RATE:
                t = t.lower()
            sent["text_clean"], sent["text"], sent["typos"] = sent["text"], t, typos

    # ---- question (options in random order)
    opts = [target, neg] if rng.random() < 0.5 else [neg, target]
    qtext = _fill(rng.choice(QUESTIONS), P=names[root], A=names[opts[0]], B=names[opts[1]])
    text = " ".join(s["text"] for s in sentences) + " " + qtext

    path = _proof_path(n, edges, root, target)
    steps = [edge_sentence[(path[i], path[i + 1])] for i in range(len(path) - 1)]
    return {"level": level, "text": text, "question": qtext,
            "options": [names[opts[0]], names[opts[1]]], "label": 0 if opts[0] == target else 1,
            "names": names, "edges": edges, "root": root, "target": target, "neg_target": neg,
            "sentences": sentences, "steps": steps}


def _proof_path(n: int, edges: list[list[int]], root: int, target: int) -> list[int]:
    adj: dict[int, list[int]] = {}
    for s, d in edges:
        adj.setdefault(s, []).append(d)
    prev, q = {root: None}, deque([root])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in prev:
                prev[v] = u
                q.append(v)
    path = [target]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path[::-1]


def example_rng(seed: int, split: str, index: int, level: str) -> random.Random:
    return random.Random(f"prosqa_text|{seed}|{split}|{index}|{level}")


def render_split(examples: list[dict[str, Any]], level: str, split: str, seed: int = 0) -> list[dict[str, Any]]:
    pool = pool_for_split(split)
    out = []
    for i, ex in enumerate(examples):
        r = render(ex, level, example_rng(seed, split, i, level), pool)
        r["id"] = f"{split}_{i}"
        r["hops"] = len(r["steps"])
        out.append(r)
    return out


# --------------------------------------------------------------------------- tokenisation

_TOKEN = re.compile(r"[A-Za-z]+|[^\sA-Za-z]")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)


# --------------------------------------------------------------------------- inverse (data checks only)
#
# The generator's own inverse: knows every template, the fillers and the example's
# names (including typo forms within edit distance 1). Used to check that the text
# encodes exactly the gold graph. It is NOT a model and never sees labels.

def _template_regex(template: str) -> re.Pattern:
    out, seen, pos = [], set(), 0
    for m in re.finditer(r"\{(\w+)\}", template):
        out.append(re.escape(template[pos:m.start()]))
        key = m.group(1)
        if key in seen:
            out.append(f"(?P={key})")
        else:
            seen.add(key)
            art = r"an? " if key[:1] in "aA" and key[1:2].isupper() else ""
            out.append(f"{art}(?P<{key}>[A-Za-z]+)")
        pos = m.end()
    out.append(re.escape(template[pos:]))
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE)


def _role(key: str) -> str:
    """Template key -> entity role: X / Y / P / A / B."""
    k = key[1:] if key[:1] in "aA" and key[1:2].isupper() else key
    return k[:-1] if k.endswith("s") and len(k) == 2 else k


_ISA_ALL = [(t["t"], "isa") for t in ISA_TRAIN + ISA_HELD] + [(t["t"], "person") for t in PERSON_TRAIN + PERSON_HELD]
_DIS_ALL = [(t, "distractor") for t, _ in DISTRACT_CONCEPT + DISTRACT_PERSON]
_PATTERNS = [(_template_regex(t), kind, t) for t, kind in _ISA_ALL + _DIS_ALL]
_Q_PATTERNS = [_template_regex(q) for q in QUESTIONS + [QUESTION_T0]]


def edit1(a: str, b: str) -> bool:
    """True if a and b are within Damerau edit distance 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                  and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    if la > lb:
        a, b = b, a
    return any(a == b[:i] + b[i + 1:] for i in range(len(b)))


def resolve(word: str, names: list[str], fuzzy: bool = True) -> int | None:
    w = word.lower()
    forms = {}
    for i, n in enumerate(names):
        forms.setdefault(n.lower(), set()).add(i)
        forms.setdefault(plural(n).lower(), set()).add(i)
    if w in forms and len(forms[w]) == 1:
        return next(iter(forms[w]))
    if not fuzzy:
        return None
    hits = {i for f, ids in forms.items() if edit1(w, f) for i in ids}
    return next(iter(hits)) if len(hits) == 1 else None


def strip_filler(s: str) -> str:
    for f in FILLERS:
        if s.lower().startswith(f.lower()):
            return s[len(f):]
    return s


def split_sentences(text: str) -> tuple[list[str], str]:
    parts = re.findall(r"[^.?]+[.?]", text)
    parts = [p.strip() for p in parts]
    return parts[:-1], parts[-1]


def inverse_parse(r: dict[str, Any]) -> dict[str, Any]:
    """Recover (edges, root, options) from rendered text using every template."""
    facts, q = split_sentences(r["text"])
    names = r["names"]
    edges, unmatched, ambiguous = [], [], []
    for s in facts:
        s2 = strip_filler(s)
        hits = [(m, kind) for pat, kind, _ in _PATTERNS for m in [pat.match(s2)] if m]
        if len(hits) != 1:
            (unmatched if not hits else ambiguous).append(s)
            continue
        m, kind = hits[0]
        if kind == "distractor":
            continue
        g = {_role(k): v for k, v in m.groupdict().items()}
        src = resolve(g["P"] if kind == "person" else g["X"], names)
        dst = resolve(g["Y"], names)
        if src is None or dst is None:
            unmatched.append(s)
            continue
        edges.append([src, dst])
    qm = [m for pat in _Q_PATTERNS for m in [pat.match(q)] if m]
    root = opts = None
    if qm:
        g = {_role(k): v for k, v in qm[0].groupdict().items()}
        root = resolve(g["P"], names)
        opts = [resolve(g["A"], names), resolve(g["B"], names)]
    return {"edges": edges, "root": root, "options": opts, "unmatched": unmatched, "ambiguous": ambiguous}
