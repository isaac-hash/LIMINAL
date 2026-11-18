"""Polite HTTP fetching: robots.txt, per-host delay, size and time limits, generic User-Agent."""
from __future__ import annotations

import time
import urllib.robotparser
from urllib.parse import urljoin, urlparse

import requests

# Generic client name on purpose: no personal contact details in requests.
USER_AGENT = "partner-scout/0.1 (company-level research crawler; respects robots.txt)"


class PoliteFetcher:
    def __init__(self, delay_s: float = 1.5, timeout_s: float = 12.0, max_bytes: int = 2_000_000,
                 user_agent: str = USER_AGENT, session: requests.Session | None = None):
        self.delay_s = delay_s
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes
        self.user_agent = user_agent
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self._last_hit: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    # ---- robots.txt ------------------------------------------------------------------
    def allowed(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(urljoin(base, "/robots.txt"), timeout=self.timeout_s)
                if r.status_code >= 400:
                    rp = None  # no robots.txt (or unreadable) -> allowed
                else:
                    rp.parse(r.text.splitlines())
            except requests.RequestException:
                rp = None
            self._robots[base] = rp
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(self.user_agent, url)

    def _wait(self, host: str) -> None:
        last = self._last_hit.get(host)
        if last is not None:
            gap = time.monotonic() - last
            if gap < self.delay_s:
                time.sleep(self.delay_s - gap)
        self._last_hit[host] = time.monotonic()

    # ---- pages -----------------------------------------------------------------------
    def get_html(self, url: str) -> tuple[str, str] | None:
        """Return (final_url, html) or None if disallowed, failed, not HTML or too large."""
        if not self.allowed(url):
            return None
        self._wait(urlparse(url).netloc)
        try:
            with self.session.get(url, timeout=self.timeout_s, stream=True, allow_redirects=True) as r:
                if r.status_code >= 400 or "html" not in r.headers.get("Content-Type", "html"):
                    return None
                chunks, size = [], 0
                for chunk in r.iter_content(65536):
                    size += len(chunk)
                    if size > self.max_bytes:
                        return None
                    chunks.append(chunk)
                enc = r.encoding or "utf-8"
                return r.url, b"".join(chunks).decode(enc, errors="replace")
        except requests.RequestException:
            return None

    def get_json(self, url: str, params: dict | None = None, auth=None, headers: dict | None = None) -> dict | None:
        """For APIs (no robots.txt check: APIs are opted in by their terms and keys)."""
        self._wait(urlparse(url).netloc)
        try:
            r = self.session.get(url, params=params, auth=auth, headers=headers, timeout=self.timeout_s)
            if r.status_code == 429:  # rate limited: back off once
                time.sleep(float(r.headers.get("Retry-After", "60")))
                r = self.session.get(url, params=params, auth=auth, headers=headers, timeout=self.timeout_s)
            if r.status_code >= 400:
                return None
            return r.json()
        except (requests.RequestException, ValueError):
            return None
