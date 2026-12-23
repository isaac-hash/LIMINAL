"""Recipe: tag each extracted claim with what it counts (population, place, year, unit) and drop mismatches in code
BEFORE calling LIMINAL. LIMINAL weighs sources; it cannot see that two figures count different things."""
import json, re

from _common import CHEAP, decide, llm

TARGET = {"quantity": "lagos_micro_enterprises", "population": "micro enterprises", "place": "Lagos",
          "unit": "count", "years": (2013, 2026)}
pages = {
    "P1": "NBS/SMEDAN 2013 survey: Lagos recorded the highest number of micro enterprises, 3,224,324.",
    "P2": "Nigeria has 39,654,385 MSMEs as of 2020, according to the NBS.",
    "P3": "Lagos has 91,097 small and medium enterprises, the 2020 MSME survey shows.",
    "P4": "A blog says Lagos is home to about 11 million small businesses.",
}
PROMPT = """Extract every figure on the pages below that could describe: {population} in {place} ({unit}).
For each, return what the figure ACTUALLY counts, even when it is a different group or place.
JSON only: {{"claims": [{{"page": "P1", "value": 123, "counts": "<population as written>", "place": "<place>",
"year": 2020, "unit": "count", "quote": "<exact words around the number>"}}]}}

{pages}"""


def norm(s: str) -> str:
    return re.sub(r"[^a-z ]", "", (s or "").lower())


def in_scope(c: dict) -> tuple[bool, str]:
    """The code check. Strict on place, unit and population; lenient on wording."""
    if norm(c.get("place")) != norm(TARGET["place"]):
        return False, f"place is {c.get('place')!r}"
    if c.get("unit") != TARGET["unit"]:
        return False, f"unit is {c.get('unit')!r}"
    if not all(w in norm(c.get("counts")) for w in norm(TARGET["population"]).split()):
        return False, f"counts {c.get('counts')!r}"
    y = c.get("year")
    if y and not TARGET["years"][0] <= int(y) <= TARGET["years"][1]:
        return False, f"year {y}"
    digits = re.sub(r"\D", "", str(int(c["value"])))
    if digits not in re.sub(r"\D", "", pages.get(c.get("page"), "")):  # grounded: the number is on the page
        return False, "number not on the page"
    return True, ""


text = "\n".join(f"[{k}] {v}" for k, v in pages.items())
reply = llm.chat.completions.create(model=CHEAP, messages=[{"role": "user", "content": PROMPT.format(pages=text, **TARGET)}],
                                    response_format={"type": "json_object"}, max_tokens=4000).choices[0].message.content
claims = json.loads(reply)["claims"]
keep = []
for c in claims:
    ok, why = in_scope(c)
    print(f"{'KEEP' if ok else 'DROP'} {c['page']} {c['value']:,.0f} ({c.get('counts')}, {c.get('place')}) {why}")
    if ok:
        keep.append({"quantity": TARGET["quantity"], "value": c["value"], "source": c["page"],
                     "source_type": "official" if c["page"] == "P1" else "blog"})
if keep:
    d = decide({"claims": keep})["decisions"][0]
    print(f"LIMINAL: {d['value']:,.0f} ({d['trust']})")
