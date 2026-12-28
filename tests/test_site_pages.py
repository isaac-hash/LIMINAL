"""What search engines, AI assistants and link previews get from the built site: they do not run its JavaScript."""
import json, os, re, tempfile

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("LIMINAL_MEMORY_DB", os.path.join(tempfile.mkdtemp(), "mem.db"))
os.environ.pop("LIMINAL_API_KEYS", None)
from liminal_api import app as A  # noqa: E402

if not (A.SITE_DIST / "404.html").is_file():
    pytest.skip("site not built (cd site && npm run build)", allow_module_level=True)
c = TestClient(A.app)
SEO = json.loads((A.ROOT / "site" / "src" / "seo.json").read_text(encoding="utf-8"))


def test_each_page_has_its_own_head():
    for p in SEO["pages"]:
        r = c.get(p["path"])
        assert r.status_code == 200 and r.text.count("<title>") == 1 and p["title"].split(" | ")[0] in r.text, p["path"]
        assert ('content="noindex"' in r.text) != p["index"] and (f'rel="canonical" href="{SEO["site"]}{p["path"]}"' in r.text) == p["index"]
    assert c.get("/demo/").status_code == 200 and c.head("/").status_code == 200


def test_public_pages_carry_their_text():
    home, demo = c.get("/").text, c.get("/demo").text
    assert "graph-based latent reasoning model" in home and "Watch it decide." in demo and "YOUR DOMAIN" not in home
    data = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', home, re.S)[1])
    assert {x["@type"] for x in data["@graph"]} == {"Organization", "WebSite", "WebAPI", "FAQPage"}
    guide = c.get("/guide").text
    assert "LIMINAL API guide" in guide and all(x["name"] in home for x in data["@graph"][3]["mainEntity"])
    for page in (home, demo, guide):
        for f in re.findall(r'(?:src|href)="(/[^"]+\.(?:css|js|svg|ico|png|json)(?:\?v=\d+)?)"', page):
            assert c.get(f).status_code == 200, f


def test_crawler_files_and_unknown_addresses():
    for f, kind, text in (("robots.txt", "text/plain", "Sitemap: "), ("llms.txt", "text/plain", "# LIMINAL"), ("sitemap.xml", "xml", "<urlset")):
        r = c.get("/" + f)
        assert kind in r.headers["content-type"] and text in r.text and SEO["site"] in r.text and "{site}" not in r.text
    r = c.get("/no-such-page")
    assert r.status_code == 404 and "noindex" in r.text and '<div id="root">' in r.text
    assert c.get("/v1/nope").json()["error"]["type"] == "not_found_error"
    assert "import" not in c.get("/..%2f..%2fliminal_api%2fapp.py").text[:200]


def _has(got, want):
    """`got` has everything in `want` (the guide shows the main fields only)."""
    if isinstance(want, dict):
        return all(k in got and _has(got[k], v) for k, v in want.items())
    if isinstance(want, list):
        return len(got) == len(want) and all(map(_has, got, want))
    return got == pytest.approx(want, abs=0.01) if isinstance(want, float) else got == want


def test_guide_examples_are_what_the_api_answers():
    ex, h = json.loads((A.ROOT / "site/src/pages/guide/examples.json").read_text(encoding="utf-8")), {"Authorization": "Bearer guide"}
    r = c.post("/v1/chat/completions", headers=h, json={"model": "liminal/decide", "messages": [{"role": "user", "content": json.dumps(ex["decide"])}]}).json()
    assert _has(r["liminal"], ex["decided"]) and json.loads(r["choices"][0]["message"]["content"]) == r["liminal"]
    assert c.post("/v1/memory/record", headers=h, json=ex["record"]).status_code == 200
    assert _has(c.post("/v1/memory/current", headers=h, json=ex["ask"]).json(), ex["current"])


def test_skill_matches_the_server():
    from liminal_api import documents as DOC
    skill = c.get("/skill.md").text
    assert SEO["site"] in skill and all(m["id"] in skill for m in A.MODEL_CARDS) and f"Up to {DOC.MAX_DOCS} documents" in skill
    # "Without `verify` the label is always `check`", even when every document agrees
    req = DOC.DocumentsRequest(question="When was the bridge opened?", documents=["It opened in 1932."] * 3)
    out = A._documents_engine().answer(req, extracted=[{"answer": "1932", "entity": "bridge"}] * 3)
    assert out["answers"] == ["1932"] and out["trust"] == "check"
