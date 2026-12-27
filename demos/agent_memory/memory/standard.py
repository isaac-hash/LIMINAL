"""How agent memory is normally built, before LIMINAL.

A memory store keeps the facts extracted from each chat, keyed by what they are about ("city", "employer"), with the
session they came from. When a new fact arrives for a key the store already has, the usual policy is that the newer
fact replaces the older one (Mem0's UPDATE, LangMem and most hand-rolled stores behave like this). A better-tuned store
only lets FIRM statements replace a fact, so "I'm thinking of moving" doesn't overwrite "I live in Leeds".

What a memory system can see about a mention: the key, the value, the session, and how it was phrased. It can NOT see
whether a firm-sounding statement was a slip or a change that later fell through: those look like ordinary updates.
"""
from __future__ import annotations

# what the phrasing reveals to a reader (an extractor tags this); slips look like updates
SHOWN = {"update": "update", "misstatement": "update", "correction": "correction", "fell_through": "fell_through",
         "passing": "passing", "plan": "plan", "third_party": "third_party", "inferred": "inferred",
         "hypothetical": "hypothetical"}
FIRM_SHOWN = {"update", "correction", "fell_through"}


def visible(mentions, key):
    """Mentions of `key` as a memory system sees them, oldest first."""
    out = []
    for i, m in enumerate(mentions):
        if m.key == key:
            out.append({"i": i, "value": m.value, "shown": SHOWN[m.kind], "session": m.session})
    return out


def latest_wins(vis):
    """Newest fact replaces older ones, whatever its phrasing."""
    return vis[-1]["value"] if vis else None


def latest_firm(vis):
    """Newest FIRM statement wins; if there is none, the newest passing mention; else the newest anything.
    Also returns whether everything said after it agrees (a simple 'am I sure?' rule for asking the user)."""
    if not vis:
        return None, False
    firm = [v for v in vis if v["shown"] in FIRM_SHOWN]
    passing = [v for v in vis if v["shown"] == "passing"]
    pick = (firm or passing or vis)[-1]
    later = [v for v in vis if v["session"] > pick["session"] and v["shown"] in FIRM_SHOWN | {"passing"}]
    sure = bool(firm) and all(v["value"] == pick["value"] for v in later)
    return pick["value"], sure
