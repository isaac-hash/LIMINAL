"""Synthetic users for the agent-memory study.

Each user has a true timeline of facts (where they live, where they work, their diet, their car, how many dogs and cats
they have) over a series of chat sessions. Across those sessions they and others MENTION the facts in different ways,
and only some mentions are right about the user's CURRENT value. The memory system sees the mentions (with how each
was said and when) and must answer "what is X now?".

Mention kinds (how a real chat assistant hears about a fact):
  update        "I've just moved to Leeds."               firm, says the new value at a change
  passing       "...back home in Leeds..."                 casual; usually the value at the time, sometimes an old habit
  plan          "I'm thinking of moving to Bristol."       an intention; it may or may not happen
  third_party   "My mum still tells people I'm in York."   someone else's view, often out of date
  inferred      the assistant guessed it from context        often wrong
  hypothetical  "If I lived in Paris I'd..."                not a claim about the user at all
  misstatement  a firm-sounding slip ("I live in Bradford")  wrong, sometimes corrected later
  correction    "Sorry, I meant Leeds, not Bradford."        firm, says the true value
  fell_through  "The Bristol move fell through, still in Leeds."  firm, restates the current value

Firm-sounding but false announcements also happen: an "update" for a change that later falls through.

Nothing here is tuned to LIMINAL: the generator knows nothing about reliability tiers. Reliabilities for the memory
layer are MEASURED on a separate dev split (see eval/synthetic.py), as a company would measure them from past chats.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict

CATEGORICAL = {
    "city": ["Lagos", "Abuja", "Leeds", "Sheffield", "Manchester", "Bristol", "London", "Ibadan", "Port Harcourt", "York"],
    "employer": ["Paystack", "Flutterwave", "Andela", "MTN", "Deloitte", "Tesco", "NHS", "Sage", "Moniepoint", "Interswitch"],
    "diet": ["vegetarian", "vegan", "pescatarian", "no restrictions", "halal", "keto"],
    "car": ["Toyota Corolla", "Honda Civic", "Kia Rio", "no car", "Ford Fiesta", "Hyundai Elantra", "Lexus RX"],
}
NUMERIC = {"dogs": (0, 3), "cats": (0, 3)}       # pets_total = dogs + cats is mentioned too (a cross-check)
KINDS = ["update", "passing", "plan", "third_party", "inferred", "hypothetical", "misstatement", "correction",
         "fell_through"]
FIRM = {"update", "correction", "fell_through", "misstatement"}   # sounds firm to a reader


@dataclass
class Mention:
    key: str                 # which fact ("city", "dogs", "pets_total")
    value: object            # what the mention says
    kind: str                # how it was said (one of KINDS)
    session: int             # when (0 = first session)
    true_then: object        # the true value at that session (for analysis only, never shown to a memory system)


@dataclass
class User:
    uid: int
    sessions: int
    final: dict              # true current value of every fact
    mentions: list = field(default_factory=list)

    def to_json(self):
        return {"uid": self.uid, "sessions": self.sessions, "final": self.final,
                "mentions": [asdict(m) for m in self.mentions]}


def _other(rng, vocab, *avoid):
    choices = [v for v in vocab if v not in avoid]
    return rng.choice(choices)


def _timeline(rng, n_sessions, start, pick_next, n_changes):
    """Return list of (session, value) change points, starting with (0, start)."""
    points = [(0, start)]
    when = sorted(rng.sample(range(2, n_sessions - 1), n_changes)) if n_changes else []
    cur = start
    for s in when:
        cur = pick_next(cur)
        points.append((s, cur))
    return points


def _value_at(points, s):
    v = points[0][1]
    for t, val in points:
        if t <= s:
            v = val
    return v


def make_user(uid: int, rng: random.Random, n_sessions: int = 30) -> User:
    final, mentions = {}, []

    def add(key, value, kind, s, true_then):
        mentions.append(Mention(key, value, kind, s, true_then))

    # ---------- categorical facts ----------
    for key, vocab in CATEGORICAL.items():
        n_changes = rng.choices([0, 1, 2], weights=[0.3, 0.45, 0.25])[0]
        points = _timeline(rng, n_sessions, rng.choice(vocab), lambda cur: _other(rng, vocab, cur), n_changes)
        final[key] = _value_at(points, n_sessions - 1)
        # the starting value is usually stated once early on
        if rng.random() < 0.8:
            add(key, points[0][1], "update", rng.randint(0, 2), points[0][1])
        # real changes: announced firmly most of the time; sometimes only implied by passing mentions
        for s, v in points[1:]:
            if rng.random() < 0.8:
                add(key, v, "update", s, v)
        # announced changes that never happened (later "fell through" only sometimes)
        if rng.random() < 0.25:
            s = rng.randint(3, n_sessions - 2)
            cur = _value_at(points, s)
            fake = _other(rng, vocab, cur)
            add(key, fake, "update", s, cur)
            if rng.random() < 0.6:
                s2 = rng.randint(s + 1, n_sessions - 1)
                add(key, _value_at(points, s2), "fell_through", s2, _value_at(points, s2))
        # plans: half of them are for the next real change, the rest never happen
        for _ in range(rng.choice([0, 0, 1, 2])):
            s = rng.randint(1, n_sessions - 2)
            future = [v for t, v in points if t > s]
            cur = _value_at(points, s)
            target = future[0] if future and rng.random() < 0.5 else _other(rng, vocab, cur)
            add(key, target, "plan", s, cur)
        # passing mentions: mostly the value at the time, sometimes an old habit
        for _ in range(rng.randint(1, 4)):
            s = rng.randint(0, n_sessions - 1)
            cur = _value_at(points, s)
            older = [v for t, v in points if t < s and v != cur]
            said = older[-1] if older and rng.random() < 0.2 else cur
            add(key, said, "passing", s, cur)
        # other people's views, often out of date
        if rng.random() < 0.35:
            s = rng.randint(0, n_sessions - 1)
            cur = _value_at(points, s)
            older = [v for t, v in points if t < s and v != cur]
            said = older[0] if older and rng.random() < 0.6 else (cur if rng.random() < 0.5 else _other(rng, vocab, cur))
            add(key, said, "third_party", s, cur)
        # assistant guesses
        if rng.random() < 0.3:
            s = rng.randint(0, n_sessions - 1)
            cur = _value_at(points, s)
            add(key, cur if rng.random() < 0.35 else _other(rng, vocab, cur), "inferred", s, cur)
        # hypotheticals
        if rng.random() < 0.2:
            s = rng.randint(0, n_sessions - 1)
            cur = _value_at(points, s)
            add(key, _other(rng, vocab, cur), "hypothetical", s, cur)
        # slips, sometimes corrected
        if rng.random() < 0.15:
            s = rng.randint(0, n_sessions - 2)
            cur = _value_at(points, s)
            add(key, _other(rng, vocab, cur), "misstatement", s, cur)
            if rng.random() < 0.6:
                add(key, cur, "correction", min(s + rng.randint(0, 2), n_sessions - 1), cur)

    # ---------- numeric facts with a cross-check (pets_total = dogs + cats) ----------
    num_points = {}
    for key, (lo, hi) in NUMERIC.items():
        n_changes = rng.choices([0, 1, 2], weights=[0.4, 0.4, 0.2])[0]
        start = rng.randint(lo, hi)
        points = _timeline(rng, n_sessions, start,
                           lambda cur, lo=lo, hi=hi: rng.choice([v for v in range(lo, hi + 1) if v != cur]), n_changes)
        num_points[key] = points
        final[key] = _value_at(points, n_sessions - 1)
        if rng.random() < 0.7:
            add(key, start, "update", rng.randint(0, 2), start)
        for s, v in points[1:]:
            if rng.random() < 0.7:
                add(key, v, "update", s, v)
        for _ in range(rng.randint(0, 3)):
            s = rng.randint(0, n_sessions - 1)
            cur = _value_at(points, s)
            older = [v for t, v in points if t < s and v != cur]
            said = older[-1] if older and rng.random() < 0.2 else cur
            add(key, said, "passing", s, cur)
        if rng.random() < 0.15:
            s = rng.randint(0, n_sessions - 1)
            cur = _value_at(points, s)
            add(key, rng.choice([v for v in range(lo, hi + 1) if v != cur]), "misstatement", s, cur)
    final["pets_total"] = final["dogs"] + final["cats"]
    for _ in range(rng.randint(0, 3)):
        s = rng.randint(0, n_sessions - 1)
        tot = _value_at(num_points["dogs"], s) + _value_at(num_points["cats"], s)
        kind = rng.choice(["passing", "passing", "update"])
        add("pets_total", tot, kind, s, tot)

    mentions.sort(key=lambda m: (m.session, rng.random()))
    return User(uid, n_sessions, final, mentions)


def make_users(n: int, seed: int) -> list[User]:
    rng = random.Random(seed)
    return [make_user(i, rng) for i in range(n)]
