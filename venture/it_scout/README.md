# IT scout

Finds UK **managed IT service providers (MSPs)** and IT operations teams that could be design partners for the IT version of the product: **filling in the missing dependencies in their IT asset records (the CMDB) from tickets, runbooks and post-mortems, with evidence, plus verified answers to "what breaks if X fails?"**

It's separate from the factory scout (`venture/partner_scout`). It has its own config, leads, database (`data/it_scout.db`) and reports (`reports/`), and shares only the engine code. Nothing here changes the factory scout's results.

```bash
python venture/it_scout/scout_it.py run        # discover, crawl, score, report
python venture/it_scout/scout_it.py rescore    # after editing weights: re-score from cached pages, no network
python venture/it_scout/scout_it.py list
python venture/it_scout/scout_it.py mark web:example-msp.co.uk shortlisted --notes "ITIL, NHS clients"
```

## Why MSPs first

- **One MSP is many IT estates.** A design partner with 40 clients is 40 dependency graphs.
- **They live with the pain:** tickets, outages, SLA penalties, and client asset records that are always out of date.
- **They're reachable.** Hundreds of UK MSPs publish what they do, and they're used to trialling tools.

## What it looks for (weights in `config.yaml`)

| Signal | Meaning |
|---|---|
| `itsm_maturity` | ITIL, ISO 20000, ServiceNow, CMDB, change / incident / problem management: they have the records to enrich |
| `dependency_complexity` | Hybrid and multi-cloud, multi-site, data centres, legacy: deep, partly undocumented graphs |
| `regulated_clients` | ISO 27001, FCA, NHS, legal, DORA / NIS2, operational resilience: clients must prove impact analysis |
| `operational_pain` | Downtime, root cause, major incident, SLA, single point of failure |
| `monitoring_ops` | 24/7 NOC / SOC, RMM, observability: data already flowing |

**Classification:**
- `msp` means there's evidence they run IT for clients.
- `vendor` means a software product company (free trial, pricing plans, book a demo). These are listed separately as competitors or channel partners.
- `unclear` means neither (score capped).

## Keys

The Brave key was copied from the factory scout's config into `config.yaml` (gitignored). Companies House stays off until you have a **live** key. Its IT search uses SIC codes 62020, 62030, 62090 and 63110.

## Next step after a run

Read the evidence for the top leads, shortlist 15, and use `CONVERSATION_SCRIPT.md`.
