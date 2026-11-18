"""Crawl a company's own site (a few relevant pages) and score design-partner fit, with evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from fetch import PoliteFetcher
from sources import Candidate, domain

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(\+?\d[\d\s().-]{8,}\d)")
INTERESTING_PATH = re.compile(
    r"about|quality|accredit|certif|approval|career|job|vacanc|news|industr|sector|capabilit|"
    r"service|technolog|innovation|sustainab|case", re.I)


@dataclass
class Fit:
    score: float = 0.0
    groups: dict[str, int] = field(default_factory=dict)       # group -> hits
    evidence: dict[str, list[tuple[str, str]]] = field(default_factory=dict)  # group -> [(snippet, url)]
    pages: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    kind: str = "unclear"          # manufacturer | vendor | unclear


def visible_text(html: str) -> tuple[str, BeautifulSoup]:
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "svg", "form"]):
        t.decompose()
    text = " ".join(soup.get_text(" ", strip=True).split())
    return text, soup


def redact(s: str) -> str:
    """Company-level evidence only: strip email addresses and phone numbers from snippets."""
    return PHONE.sub("[phone]", EMAIL.sub("[email]", s))


def snippet(text: str, start: int, end: int, width: int = 110) -> str:
    a, b = max(0, start - width), min(len(text), end + width)
    return redact(("…" if a else "") + text[a:b].strip() + ("…" if b < len(text) else ""))


def site_name(html: str) -> str | None:
    """The site's own name: og:site_name, else application-name meta. None if absent."""
    soup = BeautifulSoup(html, "html.parser")
    for attrs in ({"property": "og:site_name"}, {"name": "application-name"}, {"name": "og:site_name"}):
        m = soup.find("meta", attrs=attrs)
        if m and (m.get("content") or "").strip():
            return " ".join(m["content"].split())[:80]
    return None


def crawl_site(website: str, fetcher: PoliteFetcher, max_pages: int) -> list[tuple[str, str]]:
    """Homepage plus up to max_pages-1 same-site pages whose link looks relevant."""
    got = fetcher.get_html(website)
    if not got:
        return []
    final, html = got
    pages = [(final, html)]
    home = domain(final)
    _, soup = visible_text(html)
    links = []
    for a in soup.find_all("a", href=True):
        href = urljoin(final, a["href"]).split("#")[0]
        if domain(href) != home or href in links or href.rstrip("/") == final.rstrip("/"):
            continue
        if INTERESTING_PATH.search(urlparse(href).path) or INTERESTING_PATH.search(a.get_text(" ")):
            links.append(href)
    seen = {final.rstrip("/")}
    for href in links[: max_pages - 1]:
        g = fetcher.get_html(href)
        if g and g[0].rstrip("/") not in seen:   # links that redirect to a page we already have
            seen.add(g[0].rstrip("/"))
            pages.append(g)
    return pages


UK_POSTCODE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b")
UK_WORDS = re.compile(r"\b(United Kingdom|UK|England|Scotland|Wales|Northern Ireland)\b")


def page_texts(pages: list[tuple[str, str]], max_chars: int = 100_000) -> list[tuple[str, str]]:
    """(url, html) -> (url, visible text), the form that is cached and scored."""
    return [(u, visible_text(h)[0][:max_chars]) for u, h in pages]


def _count(terms: list[str], texts: list[tuple[str, str]]):
    for term in terms:
        pat = re.compile(r"\b" + re.escape(term) + r"\b", re.I)
        for url, text in texts:
            for m in pat.finditer(text):
                yield term, url, text, m


def score_candidate(c: Candidate, pages: list[tuple[str, str]], cfg: dict) -> Fit:
    return score_texts(c, page_texts(pages), cfg)


def score_texts(c: Candidate, texts: list[tuple[str, str]], cfg: dict) -> Fit:
    fit = Fit(pages=[u for u, _ in texts])
    raw = 0.0
    per_group = cfg.get("evidence_per_group", 2)
    for group, spec in cfg["signals"].items():
        hits, ev = 0, []
        for term, url, text, m in _count(spec["terms"], texts):
            hits += 1
            if len(ev) < per_group and all(url != e[1] or term.lower() not in e[0].lower() for e in ev):
                ev.append((snippet(text, m.start(), m.end()), url))
        if hits:
            fit.groups[group] = hits
            fit.evidence[group] = ev
            raw += spec["weight"] * min(hits, spec.get("cap", 3))
    # size proxy from Companies House accounts type
    size_bonus = cfg.get("accounts_type_bonus", {}).get(c.accounts_type or "", 0)
    if size_bonus:
        fit.reasons.append(f"accounts type '{c.accounts_type}' ({size_bonus:+})")
    raw += size_bonus
    # preferred SIC prefixes (e.g. aerospace, medical devices: regulated traceability)
    for prefix, bonus in cfg.get("sic_bonus", {}).items():
        if any(s.startswith(str(prefix)) for s in c.sic_codes):
            raw += bonus
            fit.reasons.append(f"SIC {prefix}* ({bonus:+})")
            break
    for group in fit.groups:
        fit.reasons.append(f"{group}: {fit.groups[group]} mention(s)")
    score = 100 * max(0.0, min(raw, cfg["max_raw"])) / cfg["max_raw"]

    # ---- what kind of organisation is this? (software vendors use the same vocabulary) ----
    cl = cfg.get("classify", {})
    if texts:
        cap = cl.get("per_term_cap", 3)   # one repeated word can't decide the label on its own

        def capped(terms):
            hits, per = [], {}
            for t, url, text, m in _count(terms, texts):
                per[t] = per.get(t, 0) + 1
                if per[t] <= cap:
                    hits.append((t, url, text, m))
            return hits
        # The target kind is configurable: "manufacturer" for the factory scout, "msp" for the IT scout.
        label = cl.get("target_label", "manufacturer")
        target_terms = cl.get("target_terms", cl.get("manufacturer_terms", []))
        vendor_hits = len(capped(cl.get("vendor_terms", [])))
        maker = capped(target_terms)
        if vendor_hits >= cl.get("vendor_min_hits", 2) and vendor_hits >= len(maker):
            fit.kind = "vendor"
            score *= cl.get("vendor_factor", 0.2)
            fit.reasons.append(f"looks like a software vendor ({vendor_hits} vendor phrases)")
        elif maker:
            fit.kind = label
            t, url, text, m = maker[0]
            fit.evidence[label] = [(snippet(text, m.start(), m.end()), url)]
        else:
            score = min(score, cl.get("unclear_cap", 40))
            fit.reasons.append(f"no evidence they are a {cl.get('target_description', label)} (score capped)")
        alltext = " ".join(t for _, t in texts)
        if cl.get("uk_penalty") and not (UK_POSTCODE.search(alltext) or UK_WORDS.search(alltext)):
            score = max(0.0, score - cl["uk_penalty"])
            fit.reasons.append(f"no UK address or mention (-{cl['uk_penalty']})")
    else:
        fit.reasons.append("no website crawled")
    fit.score = round(score, 1)
    return fit
