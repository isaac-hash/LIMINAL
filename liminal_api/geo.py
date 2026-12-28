"""The country a request came from. Only the two-letter country code is ever stored, never the address.

LIMINAL_COUNTRY_HEADER   a header set by the proxy in front of this server, e.g. CF-IPCountry behind Cloudflare. Set it ONLY when
                         every request passes through that proxy: otherwise callers can write what they like in it.
LIMINAL_GEOIP_FILE       an IP-to-country list: CSV lines "first,last,CC", plain or .gz (default data/dbip-country-lite.csv.gz,
                         used when it exists). The free monthly list from db-ip.com fits; it asks for a link to DB-IP where the
                         results are shown (the admin page has it).
Without either, a request's country is unknown.
"""
from __future__ import annotations

import array, bisect, gzip, json, logging, os, socket, threading
from ipaddress import ip_address
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_ALL = ("ADAEAFAGAIALAMAOAQARASATAUAWAXAZBABBBDBEBFBGBHBIBJBLBMBNBOBQBRBSBTBVBWBYBZCACCCDCFCGCHCICKCLCMCNCOCRCUCVCWCXCYCZDEDJDKDMDODZECEEEGEH"
        "ERESETFIFJFKFMFOFRGAGBGDGEGFGGGHGIGLGMGNGPGQGRGSGTGUGWGYHKHMHNHRHTHUIDIEILIMINIOIQIRISITJEJMJOJPKEKGKHKIKMKNKPKRKWKYKZLALBLCLILKLRLSLTLULV"
        "LYMAMCMDMEMFMGMHMKMLMMMNMOMPMQMRMSMTMUMVMWMXMYMZNANCNENFNGNINLNONPNRNUNZOMPAPEPFPGPHPKPLPMPNPRPSPTPWPYQARERORSRURWSASBSCSDSESGSHSISJSKSLSM"
        "SNSOSRSSSTSVSXSYSZTCTDTFTGTHTJTKTLTMTNTOTRTTTVTWTZUAUGUMUSUYUZVAVCVEVGVIVNVUWFWSXKYEYTZAZMZW")
CODES = frozenset(_ALL[i:i + 2] for i in range(0, len(_ALL), 2))


def code(value: str | None) -> str | None:
    """A country chosen by a person: a two-letter code, or None for not set."""
    value = (value or "").strip().upper()
    if value and value not in CODES:
        raise ValueError("choose a country from the list")
    return value or None


class Table:
    """Sorted address ranges in flat arrays (about 7 MB for 700,000 ranges). IPv6 is kept to its first 64 bits."""

    def __init__(self, path: Path):
        self.v4 = (array.array("Q"), array.array("Q"), bytearray())
        self.v6 = (array.array("Q"), array.array("Q"), bytearray())
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="ascii") as f:
            for line in f:
                first, last, cc = line.strip().replace('"', "").split(",")[:3]
                six = ":" in first
                part = self.v6 if six else self.v4
                n = [int.from_bytes(socket.inet_pton(socket.AF_INET6 if six else socket.AF_INET, a)[:8], "big") for a in (first, last)]
                if part[0] and n[0] < part[0][-1]:
                    raise ValueError("the ranges are not in order")
                part[0].append(n[0]); part[1].append(n[1]); part[2].extend(cc.encode())

    def find(self, address: str) -> str:
        try:
            ip = ip_address(address)
        except ValueError:
            return ""
        ip = getattr(ip, "ipv4_mapped", None) or ip
        first, last, cc = self.v4 if ip.version == 4 else self.v6
        n = int(ip) if ip.version == 4 else int(ip) >> 64
        i = bisect.bisect_right(first, n) - 1
        found = cc[2 * i:2 * i + 2].decode() if i >= 0 and n <= last[i] else ""
        return found if found in CODES else ""


_table: Table | None = None


def _file() -> Path:
    return Path(os.environ.get("LIMINAL_GEOIP_FILE") or ROOT / "data" / "dbip-country-lite.csv.gz")


def _load() -> None:
    global _table
    log = logging.getLogger("liminal_api")
    try:
        _table = Table(_file())
        log.info(json.dumps({"event": "geoip", "ranges": len(_table.v4[0]) + len(_table.v6[0])}))
    except (OSError, ValueError, EOFError) as e:      # a bad list must not stop the API: countries stay unknown
        log.warning(json.dumps({"event": "geoip_failed", "file": str(_file()), "error": str(e)[:200]}))


def start() -> None:
    """At server start: read the list in the background (a few seconds)."""
    if _table is None and (os.environ.get("LIMINAL_GEOIP_FILE") or _file().exists()):
        threading.Thread(target=_load, daemon=True, name="geoip").start()


def on() -> bool:
    return bool(os.environ.get("LIMINAL_COUNTRY_HEADER")) or _table is not None


def of(request) -> str:
    """The request's country code, or '' when unknown."""
    header = os.environ.get("LIMINAL_COUNTRY_HEADER")
    if header:
        cc = request.headers.get(header, "").strip().upper()
        return cc if cc in CODES else ""
    return _table.find(request.client.host) if _table and request.client else ""
