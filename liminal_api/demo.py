"""The public demo page (/demo): fixed examples, run for anyone, without a key.

A visitor can only name an example. Nothing they send reaches a model, nothing is stored or charged, and no LLM is called
(liminal/documents is not here), so the only cost is a few milliseconds of CPU, limited per address and in total.
"""
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from liminal_api import decide as D
from liminal_api.account_routes import Throttle

PLACE = {"place": "Nigeria"}
CASES = [
    {"id": "mixed", "title": "Sources disagree",
     "blurb": "An agent researching a market found four figures for the number of MSMEs in Nigeria.",
     "request": {"quantities": [{"id": "ng_msmes", "label": "MSMEs in Nigeria", "scope": PLACE}], "claims": [
         {"quantity": "ng_msmes", "value": 39654385, "source": "SMEDAN/NBS MSME survey", "source_type": "official", "scope": PLACE},
         {"quantity": "ng_msmes", "value": 39700000, "source": "Guardian.ng, citing the survey", "source_type": "news", "scope": PLACE},
         {"quantity": "ng_msmes", "value": 73000000, "source": "A startup blog post", "source_type": "blog", "scope": PLACE},
         {"quantity": "ng_msmes", "value": 3200000, "source": "Lagos State business report", "source_type": "government", "scope": {"place": "Lagos"}}]}},
    {"id": "weak", "title": "Only weak sources",
     "blurb": "The same question, but nothing reliable: two blogs and a forum post that don't agree.",
     "request": {"claims": [
         {"quantity": "ng_msmes", "value": 41000000, "source": "A consultancy blog", "source_type": "blog"},
         {"quantity": "ng_msmes", "value": 52000000, "source": "A Nairaland thread", "source_type": "forum"},
         {"quantity": "ng_msmes", "value": 39000000, "source": "A company pitch deck", "source_type": "company"}]}},
]


def _rec(key, value, source, step, quote):
    return {"kind": "record", "rec": {"key": key, "value": value, "source": source, "step": step, "quote": quote}}


STEPS = [
    _rec("tests", "passing", "tool", 3, "pytest: 42 passed"),
    _rec("tests", "failing", "tool", 5, "pytest: 2 failed, exit code 1"),
    _rec("tests", "passing", "agent", 6, "Good, the tests pass now. Moving on."),
    {"kind": "ask", "keys": ["tests"],
     "note": "Standard memory (newest note wins) would answer 'passing' here, and the agent would ship broken code."},
    _rec("tests", "passing", "tool", 9, "pytest: 44 passed, exit code 0"),
    {"kind": "ask", "keys": ["tests"], "note": "Now a tool shows it, so it is safe to act on."},
    _rec("package_manager", "npm", "user", 1, "we use npm"),
    _rec("package_manager", "bun", "user", 20, "we switched to bun last week"),
    _rec("deploy_target", "staging", "plan", 21, "I'll deploy to staging next"),
    {"kind": "ask", "keys": ["package_manager", "deploy_target"], "note": "Changes are followed; a plan is never treated as done."},
]

by_visitor, everyone = Throttle(30, 60), Throttle(300, 60)      # runs a minute
router = APIRouter(prefix="/v1/demo", tags=["demo page"])


def _limited(request: Request) -> JSONResponse | None:
    if by_visitor.allow(request.client.host if request.client else "?") and everyone.allow("all"):
        return None
    return JSONResponse({"error": {"message": "the demo is busy; try again in a minute", "type": "rate_limit_error", "code": 429}},
                        429, headers={"Retry-After": "60"})


def _unknown() -> JSONResponse:
    return JSONResponse({"error": {"message": "no such example", "type": "not_found_error", "code": 404}}, 404)


@router.get("")
def examples():
    return {"decide": CASES, "memory": STEPS}


@router.post("/decide/{case}")
def run_decide(case: str, request: Request):
    """liminal/decide on one built-in example."""
    found = next((c for c in CASES if c["id"] == case), None)
    if not found:
        return _unknown()
    return _limited(request) or {**request.app.state.engines["decide"]().run(D.DecideRequest(**found["request"])), "model": "liminal/decide"}


@router.post("/memory/{step}")
def run_memory(step: int, request: Request):
    """The question at STEPS[step], answered by agent memory from the records before it. Nothing is stored."""
    if not 0 <= step < len(STEPS) or STEPS[step]["kind"] != "ask":
        return _unknown()
    if refused := _limited(request):
        return refused
    rows = [{"id": i, **s["rec"]} for i, s in enumerate(STEPS[:step]) if s["kind"] == "record"]
    memory = request.app.state.engines["memory"]()
    return {"facts": [memory.resolve(k, [r for r in rows if r["key"] == k]) for k in STEPS[step]["keys"]]}
