"""Design-partner scout for the LIMINAL knowledge-graph product.

    python venture/partner_scout/scout.py run    [--config CONFIG] [--limit N]
    python venture/partner_scout/scout.py rescore                # re-score from cached pages (after editing weights)
    python venture/partner_scout/scout.py report [--config CONFIG]
    python venture/partner_scout/scout.py mark KEY STATUS [--notes "..."]
    python venture/partner_scout/scout.py list   [--status shortlisted]

`run` = collect candidates from every enabled source -> find missing websites (optional)
-> crawl a few pages per site -> score fit -> write reports/<date>.md and .csv.
Re-running only re-scores companies older than `rescore_days`, so it is safe to schedule.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import yaml  # noqa: E402

from fetch import PoliteFetcher  # noqa: E402
from score import crawl_site, page_texts, score_texts, site_name  # noqa: E402
from sources import companies_house, csv_source, find_website, seed_pages, web_discovery  # noqa: E402
from store import STATUSES, Store  # noqa: E402


def load_cfg(path: str | None) -> dict:
    p = Path(path) if path else HERE / "config.yaml"
    if not p.exists():
        p = HERE / "config.example.yaml"
        print(f"[config] using {p.name} (copy it to config.yaml to customise)")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_dir"] = p.parent
    return cfg


def resolve(cfg: dict, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else cfg["_dir"] / p


def collect(cfg: dict, fetcher: PoliteFetcher) -> list:
    src = cfg["sources"]
    found = []
    if src.get("companies_house", {}).get("enabled"):
        found += companies_house(src["companies_house"], fetcher)
    if src.get("csv", {}).get("enabled"):
        c = dict(src["csv"])
        c["files"] = [str(resolve(cfg, f)) for f in c.get("files", [])]
        found += csv_source(c)
    if src.get("web_search", {}).get("enabled"):
        found += web_discovery(src["web_search"], fetcher)
    if src.get("seed_pages", {}).get("enabled"):
        found += seed_pages(src["seed_pages"], fetcher)
    return found


def cmd_run(cfg: dict, limit: int | None) -> Path:
    crawl = cfg.get("crawl", {})
    fetcher = PoliteFetcher(delay_s=crawl.get("delay_s", 1.5), timeout_s=crawl.get("timeout_s", 12))
    store = Store(resolve(cfg, cfg.get("db", "data/scout.db")))

    cands = collect(cfg, fetcher)
    new = sum(store.upsert_candidate(c) for c in cands)
    print(f"[collect] {len(cands)} candidates, {new} new")

    due = store.needs_scoring(cfg.get("rescore_days", 30))
    if limit:
        due = due[:limit]
    search_cfg = cfg["sources"].get("web_search", {})
    for i, key in enumerate(due, 1):
        c = store.candidate(key)
        if not c.website and search_cfg.get("enabled"):
            site = find_website(c, search_cfg, fetcher)
            if site:
                c.website = site
                store.set_website(key, site)
        pages = crawl_site(c.website, fetcher, crawl.get("max_pages", 6)) if c.website else []
        if c.source == "search" and pages:      # search titles make poor names; prefer the site's own
            own = site_name(pages[0][1])
            if own:
                c.name = own
                store.rename(key, own)
        texts = page_texts(pages)
        store.save_pages(key, texts)
        fit = score_texts(c, texts, cfg["scoring"])
        store.save_fit(key, fit.score, fit_dict(fit))
        print(f"[score {i}/{len(due)}] {fit.score:5.1f} {fit.kind:<12} {c.name}  ({c.website or 'no website'})")
    return cmd_report(cfg, store)


def fit_dict(fit) -> dict:
    return {"groups": fit.groups, "evidence": fit.evidence, "pages": fit.pages,
            "reasons": fit.reasons, "kind": fit.kind}


def cmd_rescore(cfg: dict) -> Path:
    """Re-score every company from cached page text (after editing weights); no network."""
    store = Store(resolve(cfg, cfg.get("db", "data/scout.db")))
    n = 0
    for key in store.keys():
        texts = store.texts(key)
        if texts is None:
            continue
        fit = score_texts(store.candidate(key), texts, cfg["scoring"])
        store.save_fit(key, fit.score, fit_dict(fit), touch=False)
        n += 1
    print(f"[rescore] {n} companies re-scored from cache")
    return cmd_report(cfg, store)


def cmd_report(cfg: dict, store: Store | None = None) -> Path:
    store = store or Store(resolve(cfg, cfg.get("db", "data/scout.db")))
    every = store.ranked(cfg.get("report", {}).get("min_score", 0))
    kinds = set(cfg.get("report", {}).get("kinds", ["manufacturer", "unclear"]))
    title = cfg.get("report", {}).get("title", "Design-partner leads")
    kind_of = lambda r: json.loads(r["fit_json"] or "{}").get("kind", "unclear")  # noqa: E731
    rows = [r for r in every if kind_of(r) in kinds]
    others = [r for r in store.ranked(0) if kind_of(r) not in kinds]
    top = cfg.get("report", {}).get("top", 50)
    out_dir = resolve(cfg, cfg.get("report", {}).get("dir", "reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{date.today().isoformat()}"

    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "score", "kind", "status", "name", "website", "company_number", "locality",
                    "source", "signals", "key"])
        for i, r in enumerate(rows, 1):
            c = json.loads(r["candidate_json"])
            fit = json.loads(r["fit_json"] or "{}")
            w.writerow([i, r["score"], fit.get("kind", ""), r["status"], r["name"], r["website"] or "", c.get("company_number") or "",
                        c.get("locality") or "", r["source"],
                        "; ".join(f"{g}={n}" for g, n in fit.get("groups", {}).items()), r["key"]])

    lines = [f"# {title} — {date.today().isoformat()}", "",
             f"{len(rows)} scored companies at or above the threshold; top {min(top, len(rows))} below.",
             "Scores rank *fit signals on public pages*, not willingness. Verify before contacting anyone.", ""]
    for i, r in enumerate(rows[:top], 1):
        c = json.loads(r["candidate_json"])
        fit = json.loads(r["fit_json"] or "{}")
        lines += [f"## {i}. {r['name']} — {r['score']}  ({fit.get('kind', '?')}, {r['status']})", "",
                  f"- Website: {r['website'] or '—'}   Company no.: {c.get('company_number') or '—'}   "
                  f"Locality: {c.get('locality') or '—'}   Source: {r['source']}",
                  f"- Why: {', '.join(fit.get('reasons', [])) or '—'}", f"- Key: `{r['key']}`"]
        for g, ev in fit.get("evidence", {}).items():
            for snip, url in ev:
                lines.append(f"  - *{g}*: “{snip}” ([page]({url}))")
        lines.append("")
    if others:
        lines += ["## Not design partners (excluded above)", "",
                  "Software / consulting vendors using the same vocabulary: possible competitors or channel partners.", ""]
        lines += [f"- {r['name']} — {r['website'] or ''} ({kind_of(r)})" for r in others]
    Path(f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {stem}.md and {stem}.csv")
    return Path(f"{stem}.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "rescore", "report", "mark", "list"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int, help="score at most N companies this run")
    ap.add_argument("--notes")
    ap.add_argument("--status", choices=STATUSES)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.command == "run":
        cmd_run(cfg, a.limit)
    elif a.command == "rescore":
        cmd_rescore(cfg)
    elif a.command == "report":
        cmd_report(cfg)
    elif a.command == "mark":
        if len(a.args) != 2:
            ap.error("mark KEY STATUS")
        Store(resolve(cfg, cfg.get("db", "data/scout.db"))).mark(a.args[0], a.args[1], a.notes)
        print(f"{a.args[0]} -> {a.args[1]}")
    else:
        rows = Store(resolve(cfg, cfg.get("db", "data/scout.db"))).ranked()
        for r in rows:
            if a.status is None or r["status"] == a.status:
                kind = json.loads(r["fit_json"] or "{}").get("kind", "?")
                print(f"{r['score']:5.1f}  {kind:<12} {r['status']:<11} {r['name']}  {r['website'] or ''}  [{r['key']}]")


if __name__ == "__main__":
    main()
