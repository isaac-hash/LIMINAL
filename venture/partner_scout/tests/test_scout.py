"""Offline end-to-end tests: a local HTTP server plays both a company website and the Companies House API.

    python -m pytest -q venture/partner_scout/tests
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import scout  # noqa: E402
from fetch import PoliteFetcher  # noqa: E402
from score import crawl_site, redact, score_candidate  # noqa: E402
from sources import Candidate, domain, is_company_site  # noqa: E402
from store import Store  # noqa: E402

HITS: list[str] = []

PAGES = {
    "/robots.txt": ("text/plain", "User-agent: *\nDisallow: /acme/private\n"),
    "/acme/": ("text/html", """<html><body><h1>Acme Aero Components</h1>
        <p>AS9100 certified precision engineering of complex assemblies. Full lot traceability.</p>
        <a href="/acme/quality">Quality</a> <a href="/acme/careers">Careers</a>
        <a href="/acme/private/plans">Private</a> <a href="https://linkedin.com/company/acme">LinkedIn</a>
        <p>Our machine shop in Derby, DE1 1AA, United Kingdom.</p>
        <p>Call 01234 567890 or email sales@acme.example</p></body></html>"""),
    "/vendor/": ("text/html", """<html><body><h1>FactoryCloud</h1><p>Our platform gives you MES, ERP sync,
        traceability, OEE and root cause analytics. Industry 4.0 made easy. Book a demo or start your free trial.
        SaaS pricing plans for every UK manufacturer.</p></body></html>"""),
    "/acme/quality": ("text/html", """<html><body>Our MES and ERP give real-time data.
        We run root cause analysis and continuous improvement. Innovate UK funded pilot project.</body></html>"""),
    "/acme/careers": ("text/html", "<html><body>We are hiring a Data Engineer and a Quality Engineer.</body></html>"),
    "/acme/private/plans": ("text/html", "<html><body>SECRET digital twin</body></html>"),
    "/bakery/": ("text/html", "<html><body>Fresh bread daily.</body></html>"),
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, ctype, body):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        HITS.append(u.path)
        if u.path == "/advanced-search/companies":
            q = parse_qs(u.query)
            assert q["company_status"] == ["active"] and "28990" in q["sic_codes"][0]
            items = [] if int(q["start_index"][0]) > 0 else [
                {"company_name": "ACME AERO COMPONENTS LIMITED", "company_number": "00000001",
                 "registered_office_address": {"locality": "Derby", "postal_code": "DE1 1AA"},
                 "sic_codes": ["30300"], "date_of_creation": "1999-01-01"},
                {"company_name": "TINY WIDGETS LTD", "company_number": "00000002",
                 "registered_office_address": {"locality": "Leeds"}, "sic_codes": ["28990"]}]
            return self._send(200, "application/json", json.dumps({"items": items}))
        if u.path == "/brave":
            assert self.headers.get("X-Subscription-Token") == "brave-key"
            host = f"http://localhost:{self.server.server_address[1]}"
            results = [{"title": "Home - Acme Aero Components", "url": f"{host}/acme/"},
                       {"title": "Acme wins contract | The Manufacturer", "url": "https://www.themanufacturer.com/x"},
                       {"title": "Acme Aero | LinkedIn", "url": "https://uk.linkedin.com/company/acme"}]
            return self._send(200, "application/json", json.dumps({"web": {"results": results}}))
        if u.path.startswith("/company/"):
            t = "full" if u.path.endswith("0001") else "micro-entity"
            return self._send(200, "application/json", json.dumps({"accounts": {"last_accounts": {"type": t}}}))
        if u.path in PAGES:
            return self._send(200, *PAGES[u.path])
        self._send(404, "text/html", "nope")


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def cfg_for(tmp_path: Path, base: str) -> dict:
    cfg = yaml.safe_load((HERE / "config.example.yaml").read_text(encoding="utf-8"))
    cfg["crawl"]["delay_s"] = 0
    cfg["sources"]["companies_house"].update(enabled=True, base_url=base, sic_codes=["28990", "30300"])
    other_host = base.replace("127.0.0.1", "localhost")   # a second "domain" on the same test server
    (tmp_path / "leads.csv").write_text(f"name,website\nAcme Aero,{base}/acme/\nCorner Bakery,{other_host}/bakery/\n")
    cfg["sources"]["csv"]["files"] = ["leads.csv"]
    cfg["report"]["min_score"] = 0
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    out = scout.load_cfg(str(tmp_path / "config.yaml"))
    return out


def test_helpers():
    assert domain("https://www.Acme.co.uk/x") == "acme.co.uk"
    assert not is_company_site("https://uk.linkedin.com/company/x")
    assert is_company_site("https://acme.co.uk")
    s = redact("call 01234 567890 or mail a.b@acme.co.uk now")
    assert "567890" not in s and "@" not in s


def test_crawl_respects_robots_and_stays_on_site(server):
    HITS.clear()
    pages = crawl_site(f"{server}/acme/", PoliteFetcher(delay_s=0), max_pages=6)
    urls = [u for u, _ in pages]
    assert any(u.endswith("/acme/quality") for u in urls) and any(u.endswith("/acme/careers") for u in urls)
    assert "/acme/private/plans" not in HITS          # disallowed by robots.txt: never requested
    assert all("linkedin" not in u for u in urls)      # off-site links are not followed


def test_scoring_ranks_fit_and_cites_evidence(server):
    f = PoliteFetcher(delay_s=0)
    cfg = yaml.safe_load((HERE / "config.example.yaml").read_text(encoding="utf-8"))["scoring"]
    acme = score_candidate(Candidate("Acme", "t", sic_codes=["30300"], accounts_type="full"),
                           crawl_site(f"{server}/acme/", f, 6), cfg)
    bakery = score_candidate(Candidate("Bakery", "t"), crawl_site(f"{server}/bakery/", f, 6), cfg)
    assert acme.score > 50 > bakery.score == 0
    assert acme.kind == "manufacturer" and "manufacturer" in acme.evidence
    vendor = score_candidate(Candidate("FactoryCloud", "t"), crawl_site(f"{server}/vendor/", f, 6), cfg)
    assert vendor.kind == "vendor" and vendor.score < acme.score / 3      # same vocabulary, but a vendor
    for g in ("regulated_traceability", "digital_readiness", "hiring_signals", "operational_pain"):
        assert g in acme.groups and acme.evidence[g]
    assert "digital_twin" not in json.dumps(acme.evidence).lower()   # robots-blocked page not scored
    blob = json.dumps(acme.evidence)
    assert "567890" not in blob and "sales@" not in blob             # contact details redacted


def test_it_config_labels_msps_and_vendors():
    it_cfg = yaml.safe_load((HERE.parent / "it_scout" / "config.example.yaml").read_text(encoding="utf-8"))
    from score import score_texts
    msp = [("https://msp.example/", "Fully managed IT support for law firms and NHS trusts across the UK. "
            "Our engineers run a 24/7 service desk on ServiceNow with ITIL change management and a CMDB. "
            "We cut downtime and run root cause analysis after every major incident. ISO 27001 certified.")]
    tool = [("https://tool.example/", "SaaS CMDB and ITIL change management software. Book a demo, "
             "start your free trial, see pricing plans per user per month. Reduce downtime for UK MSPs.")]
    a = score_texts(Candidate("MSP", "t"), msp, it_cfg["scoring"])
    b = score_texts(Candidate("Tool", "t"), tool, it_cfg["scoring"])
    assert a.kind == "msp" and "msp" in a.evidence and a.score > 50
    assert b.kind == "vendor" and b.score < a.score / 3


def test_web_discovery_keeps_company_sites_only(server):
    from sources import company_name_from_title, web_discovery
    cfg = {"api_key": "brave-key", "base_url": f"{server}/brave", "discovery_queries": ["AS9100 UK"]}
    found = web_discovery(cfg, PoliteFetcher(delay_s=0))
    assert [c.name for c in found] == ["Acme Aero Components"]     # news site and LinkedIn dropped
    assert found[0].source == "search" and "AS9100 UK" in found[0].note
    assert company_name_from_title("Metal Etching | Advanced Chemical Etching", "https://ace-uk.net/") \
        == "Advanced Chemical Etching"
    assert web_discovery({"discovery_queries": ["x"]}, PoliteFetcher(delay_s=0)) == []   # no key -> skip


def test_end_to_end_run_report_and_rerun(server, tmp_path, monkeypatch):
    monkeypatch.setenv("COMPANIES_HOUSE_API_KEY", "test-key")
    cfg = cfg_for(tmp_path, server)
    md = scout.cmd_run(cfg, limit=None)
    text = md.read_text(encoding="utf-8")
    assert "Acme Aero" in text and "AS9100" in text
    store = Store(tmp_path / "data" / "scout.db")
    rows = {r["key"]: r for r in store.ranked()}
    assert "ch:00000001" in rows and "ch:00000002" in rows            # from Companies House
    acme = rows[f"web:{domain(server)}"]                              # from the CSV
    assert acme["score"] > rows["ch:00000002"]["score"] >= 0
    bakery = store.db.execute("SELECT score FROM companies WHERE name='Corner Bakery'").fetchone()
    assert bakery["score"] == 0
    ch1 = json.loads(rows["ch:00000001"]["fit_json"])
    assert any("full" in r for r in ch1["reasons"]) and any("SIC 303" in r for r in ch1["reasons"])
    # pipeline tracking + safe re-run (nothing due for re-scoring)
    store.mark("ch:00000002", "rejected", "too small")
    assert store.needs_scoring(30) == []
    assert "ch:00000002" not in {r["key"] for r in store.ranked()}
    assert (tmp_path / "reports").exists() and list((tmp_path / "reports").glob("*.csv"))
    # pages are cached, so a weight change re-scores with no network access
    assert store.texts(f"web:{domain(server)}")
    cfg["scoring"]["signals"]["regulated_traceability"]["weight"] = 0
    scout.cmd_rescore(cfg)
    assert Store(tmp_path / "data" / "scout.db").db.execute(
        "SELECT score FROM companies WHERE key=?", (f"web:{domain(server)}",)).fetchone()[0] < acme["score"]
