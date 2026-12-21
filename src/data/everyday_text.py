"""Render everyday-world records (src/data/everyday_world.py) as casual English stories + questions."""
from __future__ import annotations

import random

MALE = ["James", "Tom", "Daniel", "Michael", "David", "Peter", "George", "Samuel", "Henry", "Oliver", "Jack",
        "Harry", "Robert", "Edward", "Frank", "Arthur", "Simon", "Victor", "Kevin", "Brian", "Martin", "Paul"]
FEMALE = ["Mary", "Sarah", "Emma", "Olivia", "Sophie", "Grace", "Alice", "Lucy", "Hannah", "Chloe", "Emily",
          "Rachel", "Laura", "Helen", "Kate", "Jessica", "Amy", "Rose", "Megan", "Clara", "Julia", "Nina"]
TOWNS = ["Ashford", "Brookvale", "Carrow", "Dunmore", "Elmstead", "Fairhaven", "Glenbrook", "Hollins"]
BUILDINGS = ["the Grand Hotel", "the public library", "the old mill", "the sports centre", "the town hall",
             "the train station", "the museum", "the community college", "the shopping mall", "the hospital"]
ROOMS = ["the blue room", "the main hall", "the kitchen", "the reading room", "the gym", "room 12",
         "the cafe", "the basement", "the lounge", "the office", "the gallery", "the waiting room"]
OBJECTS = ["the red umbrella", "the laptop", "the car keys", "the old camera", "the guitar", "the wallet",
           "the football", "the blue scarf", "the phone charger", "the sunglasses", "the notebook"]
CONTAINERS = ["the black backpack", "the cardboard box", "the suitcase", "the tote bag", "the toolbox"]

KIN_WORD = {"male": {"parent": "father", "child": "son", "sib": "brother", "sp": "husband"},
            "female": {"parent": "mother", "child": "daughter", "sib": "sister", "sp": "wife"}}


def _cap(s):
    return s[0].upper() + s[1:]


def name_entities(r, rng):
    pools = {"town": TOWNS[:], "building": BUILDINGS[:], "room": ROOMS[:], "object": OBJECTS[:],
             "container": CONTAINERS[:], "male": MALE[:], "female": FEMALE[:]}
    for p in pools.values():
        rng.shuffle(p)
    names = []
    for k, g in zip(r["kinds"], r["gender"]):
        names.append(pools[g if k == "person" else k].pop())
    return names


def sentence(s, rel, d, n, g, k, rng):
    S, D = n[s], n[d]
    c = rng.random()
    if rel == "parent_of":
        if c < 0.4:
            return f"{S} is {D}'s {KIN_WORD[g[s]]['parent']}."
        if c < 0.75:
            return f"{D} is {S}'s {KIN_WORD[g[d]]['child']}."
        return f"{S} has a {KIN_WORD[g[d]]['child']} called {D}."
    if rel == "spouse_of":
        return f"{S} is married to {D}." if c < 0.5 else f"{S}'s {KIN_WORD[g[d]]['sp']} is {D}."
    if rel == "sibling_of":
        return f"{S} and {D} are siblings." if c < 0.4 else f"{S} is {D}'s {KIN_WORD[g[s]]['sib']}."
    if rel == "part_of":
        return f"{_cap(S)} is in {D}." if c < 0.5 else f"{_cap(S)} is part of {D}."
    if rel == "in":
        if k[s] == "person":
            return [f"{S} is in {D}.", f"{S} is hanging out in {D}.", f"Right now {S} is at {D}."][int(c * 3)]
        return [f"{_cap(S)} is in {D}.", f"{_cap(S)} was left in {D}.", f"Someone put {S} in {D}."][int(c * 3)]
    if rel == "carried_by":
        return f"{D} has {S} with them." if c < 0.5 else f"{D} is carrying {S}."
    if rel == "owns":
        return f"{_cap(D)} belongs to {S}." if c < 0.5 else f"{S} owns {D}."
    if rel == "likes":
        return f"{S} really likes {D}." if c < 0.5 else f"{S} gets on well with {D}."
    if rel == "older_than":
        return f"{S} is older than {D}."
    if rel == "younger_than":
        return f"{S} is younger than {D}." if c < 0.6 else f"{S} is not as old as {D}."
    raise ValueError(rel)


def render(r, seed):
    rng = random.Random(f"render|{seed}")
    n = name_entities(r, rng)
    sents = [sentence(s, rel, d, n, r["gender"], r["kinds"], rng) for s, rel, d in r["facts"]]
    rng.shuffle(sents)
    if r["qtype"] == "kinship":
        q = f"How is {n[r['obj']]} related to {n[r['subj']]}? ({n[r['obj']]} is {n[r['subj']]}'s what?)"
    elif r["qtype"] == "town":
        q = f"Which town is {n[r['subj']]} in?"
    else:
        q = f"Is {n[r['subj']]} older than {n[r['obj']]}?"
    return {"story": " ".join(sents), "question": q, "names": n}
