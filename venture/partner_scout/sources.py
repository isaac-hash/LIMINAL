"""Where candidate companies come from.

Every source yields Candidate records (company-level data only).
  - companies_house: UK register, filtered by manufacturing SIC codes (free API key needed)
  - csv:             your own list (trade-show exhibitors, Made Smarter events, contacts' firms)
  - seed_pages:      public directory / member / case-study pages; outbound company links are taken
  - web search:      optional, finds a website for companies that have none (Brave Search API key)
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from fetch import PoliteFetcher

CH_BASE = "https://api.company-information.service.gov.uk"

# Directories, social networks and registries: never treated as a company's own website.
NOT_COMPANY_SITES = {
    "linkedin.com", "facebook.com", "twitter.com", "x.com", "instagram.com", "youtube.com",
    "find-and-update.company-information.service.gov.uk", "company-information.service.gov.uk",
    "opencorporates.com", "endole.co.uk", "companycheck.co.uk", "yell.com", "bizdb.co.uk",
    "glassdoor.co.uk", "indeed.com", "indeed.co.uk", "wikipedia.org", "google.com", "bing.com",
    "duckduckgo.com", "gov.uk", "companieshouse.id", "dnb.com", "zoominfo.com", "crunchbase.com",
    # news, trade bodies, certifiers, directories, job boards, marketplaces (seen in search results)
    "themanufacturer.com", "machinery-market.co.uk", "thebusinessdesk.com", "bdaily.co.uk", "pesmedia.com",
    "mtdcnc.com", "manufacturing-today.com", "industrialnews.co.uk", "evertiq.com", "assemblymag.com",
    "bsigroup.com", "sgs.com", "lrqa.com", "adsgroup.org.uk", "midlandsaerospace.org.uk", "makeuk.org",
    "madesmarter.uk", "madeinthemidlands.com", "airframer.com", "firmbase.co", "populer.com",
    "reed.co.uk", "totaljobs.com", "cv-library.co.uk", "jobijoba.co.uk", "amazon.co.uk", "amazon.com",
    "ebay.co.uk", "alibaba.com", "medium.com", "reddit.com", "bbc.co.uk", "ac.uk", "nhs.uk", "europa.eu",
    # IT trade press, review sites and MSP directories
    "clutch.co", "goodfirms.co", "techbehemoths.com", "channelfutures.com", "crn.com", "computerweekly.com",
    "techradar.com", "g2.com", "capterra.co.uk", "capterra.com", "trustpilot.com", "itpro.com",
    "microsoft.com", "servicenow.com", "aws.amazon.com", "gartner.com", "techtarget.com", "comptia.org",
    "msspalert.com", "channelweb.co.uk", "itsupportguys.com", "upcity.com", "designrush.com",
    "foodmanufacture.co.uk", "compositesuk.co.uk", "bcmpa.org.uk", "approvedbusiness.co.uk", "rapidcision.com", "thomasnet.com", "kompass.com", "applegate.co.uk", "scoot.co.uk", "freeindex.co.uk", "cylex-uk.co.uk",
}


@dataclass
class Candidate:
    name: str
    source: str
    website: str | None = None
    company_number: str | None = None
    locality: str | None = None
    postcode: str | None = None
    sic_codes: list[str] = field(default_factory=list)
    incorporated: str | None = None
    accounts_type: str | None = None   # Companies House last accounts type: a size proxy
    note: str | None = None

    @property
    def key(self) -> str:
        if self.company_number:
            return f"ch:{self.company_number}"
        if self.website:
            return f"web:{domain(self.website)}"
        return f"name:{normalise_name(self.name)}"


def domain(url: str) -> str:
    host = urlparse(url if "://" in url else "https://" + url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def normalise_name(name: str) -> str:
    n = re.sub(r"\b(limited|ltd|plc|llp|uk|group|holdings|the)\b", " ", name.lower())
    return re.sub(r"[^a-z0-9]+", " ", n).strip()


def api_key(cfg: dict, default_env: str) -> str:
    """Key from the environment variable named in `api_key_env`, else `api_key` in config.yaml."""
    return (os.environ.get(cfg.get("api_key_env", default_env), "") or str(cfg.get("api_key") or "")).strip()


def is_company_site(url: str) -> bool:
    d = domain(url)
    return not any(d == bad or d.endswith("." + bad) for bad in NOT_COMPANY_SITES)


# ---- Companies House -------------------------------------------------------------------
def companies_house(cfg: dict, fetcher: PoliteFetcher) -> list[Candidate]:
    """Advanced company search by SIC code. Docs: developer.company-information.service.gov.uk."""
    key = api_key(cfg, "COMPANIES_HOUSE_API_KEY")
    if not key:
        print("[companies_house] no API key (env var or api_key in config.yaml); skipping (see README)")
        return []
    base = cfg.get("base_url", CH_BASE)
    auth = (key, "")  # HTTP basic auth: key as username, empty password
    out: list[Candidate] = []
    per_page = int(cfg.get("page_size", 100))
    max_results = int(cfg.get("max_results", 300))
    for location in cfg.get("locations") or [None]:
        start = 0
        while start < max_results:
            params = {"sic_codes": ",".join(cfg["sic_codes"]), "company_status": "active",
                      "size": per_page, "start_index": start}
            if location:
                params["location"] = location
            if cfg.get("incorporated_before"):
                params["incorporated_to"] = cfg["incorporated_before"]
            data = fetcher.get_json(f"{base}/advanced-search/companies", params=params, auth=auth)
            items = (data or {}).get("items") or []
            for it in items:
                addr = it.get("registered_office_address") or {}
                out.append(Candidate(
                    name=it.get("company_name", "?"), source="companies_house",
                    company_number=it.get("company_number"), locality=addr.get("locality"),
                    postcode=addr.get("postal_code"), sic_codes=it.get("sic_codes") or [],
                    incorporated=it.get("date_of_creation")))
            if len(items) < per_page:
                break
            start += per_page
    if cfg.get("fetch_profiles", True):  # accounts type = size proxy (one call per company)
        for c in out:
            prof = fetcher.get_json(f"{base}/company/{c.company_number}", auth=auth) or {}
            c.accounts_type = ((prof.get("accounts") or {}).get("last_accounts") or {}).get("type")
    return out


# ---- your own CSV ----------------------------------------------------------------------
def csv_source(cfg: dict) -> list[Candidate]:
    """CSV with a 'name' column and optional website, company_number, locality, note."""
    out = []
    for path in cfg.get("files", []):
        p = Path(path)
        if not p.exists():
            print(f"[csv] {p} not found; skipping")
            continue
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not (row.get("name") or "").strip():
                    continue
                out.append(Candidate(
                    name=row["name"].strip(), source=f"csv:{p.name}",
                    website=(row.get("website") or "").strip() or None,
                    company_number=(row.get("company_number") or "").strip() or None,
                    locality=(row.get("locality") or "").strip() or None,
                    note=(row.get("note") or "").strip() or None))
    return out


# ---- public directory pages ------------------------------------------------------------
def seed_pages(cfg: dict, fetcher: PoliteFetcher) -> list[Candidate]:
    """Take outbound links from public directory/member/case-study pages as candidate sites."""
    out, seen = [], set()
    for url in cfg.get("urls", []):
        got = fetcher.get_html(url)
        if not got:
            print(f"[seed_pages] could not fetch {url} (blocked by robots.txt or error)")
            continue
        final, html = got
        own = domain(final)
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            href = urljoin(final, a["href"])
            if not href.startswith("http") or domain(href) == own or not is_company_site(href):
                continue
            d = domain(href)
            if d in seen:
                continue
            seen.add(d)
            label = " ".join(a.get_text(" ", strip=True).split())[:80] or d
            out.append(Candidate(name=label, source=f"seed:{own}", website=f"https://{d}/",
                                 note=f"listed on {final}"))
    return out


# ---- discovery by web search -----------------------------------------------------------
def company_name_from_title(title: str, url: str) -> str:
    """Pick the title segment that looks like the company name ("Home - Acme Ltd" -> "Acme Ltd")."""
    parts = [p.strip() for p in re.split(r"\s[|\-–—:]\s", title) if p.strip()]
    d = domain(url).split(".")[0].replace("-", "")
    for p in parts:
        toks = [t for t in normalise_name(p).split() if len(t) >= 3]
        if toks and any(t in d for t in toks):
            return p[:80]
    generic = {"home", "welcome", "homepage"}
    rest = [p for p in parts if p.lower() not in generic]
    return (rest[-1] if rest else d)[:80]   # titles are usually "Page | Company": take the last part


def web_discovery(cfg: dict, fetcher: PoliteFetcher) -> list[Candidate]:
    """Run each discovery query on Brave Search; every result on a company-looking site is a candidate."""
    key = api_key(cfg, "BRAVE_SEARCH_API_KEY")
    queries = cfg.get("discovery_queries") or []
    if not key or not queries:
        return []
    base = cfg.get("base_url", "https://api.search.brave.com/res/v1/web/search")
    out, seen = [], set()
    for q in queries:
        data = fetcher.get_json(base, params={"q": q, "count": int(cfg.get("results_per_query", 20)),
                                               "country": "gb"},
                                headers={"X-Subscription-Token": key, "Accept": "application/json"})
        for r in ((data or {}).get("web") or {}).get("results", []):
            url = r.get("url", "")
            if not url.startswith("http") or not is_company_site(url):
                continue
            d = domain(url)
            if d in seen:
                continue
            seen.add(d)
            out.append(Candidate(name=company_name_from_title(r.get("title", ""), url),
                                 source="search", website=f"https://{d}/", note=f"found by query: {q}"))
    print(f"[web_discovery] {len(queries)} queries -> {len(out)} candidate sites")
    return out


# ---- optional: find a website for a company -------------------------------------------
def find_website(c: Candidate, cfg: dict, fetcher: PoliteFetcher) -> str | None:
    """Brave Search API lookup. Returns the first result that looks like the company's own site."""
    key = api_key(cfg, "BRAVE_SEARCH_API_KEY")
    if not key:
        return None
    q = f'"{c.name}" {c.locality or ""} {cfg.get("lookup_suffix", "manufacturer")}'.strip()
    data = fetcher.get_json(cfg.get("base_url", "https://api.search.brave.com/res/v1/web/search"),
                            params={"q": q, "count": 8, "country": "gb"},
                            headers={"X-Subscription-Token": key, "Accept": "application/json"})
    tokens = [t for t in normalise_name(c.name).split() if len(t) >= 3]
    for r in ((data or {}).get("web") or {}).get("results", []):
        url = r.get("url", "")
        if url.startswith("http") and is_company_site(url):
            d = domain(url).replace("-", "")
            if not tokens or any(t in d for t in tokens):   # domain should resemble the name
                return f"https://{domain(url)}/"
    return None
