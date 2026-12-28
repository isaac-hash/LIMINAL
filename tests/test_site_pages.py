"""What search engines, AI assistants and link previews get from the built site: they do not run its JavaScript."""
import json, re

import pytest
from fastapi.testclient import TestClient

from liminal_api import app as A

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
    assert {x["@type"] for x in data["@graph"]} == {"Organization", "WebSite", "WebAPI"}
    for page in (home, demo):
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
