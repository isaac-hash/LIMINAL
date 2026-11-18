# Partner scout

Finds and ranks UK manufacturers that look like good **design partners** for the LIMINAL knowledge-graph pilot. It works at company level only and leaves outreach to you.

```text
sources ─► candidates ─► (find website) ─► crawl ≤6 public pages ─► score fit ─► reports/<date>.md + .csv
  Companies House (SIC codes)                robots.txt, 1.5 s/host     7 signal groups, evidence
  your CSV of leads                          generic User-Agent         snippets + page links
  public directory pages                                                state in data/scout.db
```

## Quick start

Create your config **once**. Running the copy again overwrites your edits; `-n` refuses to overwrite:

```bash
cp -n venture/partner_scout/config.example.yaml venture/partner_scout/config.yaml
python venture/partner_scout/scout.py run
```

1. **Add leads.** Put companies in `leads.csv` (`name,website,company_number,locality,note`) and point `sources.csv.files` at it. Good places to get names: trade-show exhibitor lists, Made Smarter / Catapult event attendees, introductions.
2. **Optional: Companies House.** Register for a free API key at the Companies House developer hub (you have to create the account yourself). Paste it as `api_key: "..."` under `sources.companies_house` in `config.yaml`, or put it in the environment variable named by `api_key_env`. Then set `enabled: true`. Note: `api_key_env` takes a variable *name*, never the key itself. It searches active companies by the SIC codes in the config and adds the accounts type as a size proxy.
3. **Optional: website lookup.** Companies House doesn't give websites. A Brave Search API key (`BRAVE_SEARCH_API_KEY`, `web_search.enabled: true`) finds them. Without it, Companies House leads are scored only on SIC code and size.
4. **Read** `reports/<date>.md`. Each lead shows its score, why it scored that, and quoted evidence with links.
5. **Track your pipeline:**

```bash
python venture/partner_scout/scout.py mark ch:01234567 shortlisted --notes "AS9100, hiring data engineer"
python venture/partner_scout/scout.py list --status shortlisted
```

Statuses: `new → shortlisted → contacted → talking → partner`, or `rejected` (hidden from reports and never re-crawled).

## Running it automatically

Re-runs are safe: only new companies, and companies last scored more than `rescore_days` ago, are crawled again.

On Windows Task Scheduler, run weekly with:
- **Program:** `python`
- **Arguments:** `venture\partner_scout\scout.py run`
- **Start in:** `C:\Users\user\Desktop\LIMINAL`

Put the API keys in your user environment variables, not in the config.

## What the score means

The score is the sum of the weighted keyword hits on the company's own public pages, each group capped, mapped to 0–100. The signal groups:

| Signal | Why it matters for a knowledge-graph pilot |
|---|---|
| `regulated_traceability` (AS9100, ISO 13485, IATF 16949, traceability…) | They *must* trace parts and lots, so the graph pain is real and budgeted |
| `product_complexity` (assemblies, BOM, contract manufacturing…) | Deep part/supplier graphs, which is where multi-hop reasoning pays |
| `digital_readiness` (MES, ERP, Industry 4.0, Made Smarter…) | There's data to connect to, and someone owns it |
| `operational_pain` (root cause, downtime, OEE, CAPA…) | The problems the product addresses |
| `hiring_signals` (data engineer, reliability engineer…) | A likely internal champion |
| `innovation_openness` (Innovate UK, Catapult, KTP…) | Used to pilots and co-funded projects |
| `general_quality` (ISO 9001…) | Weak signal: almost everyone has it |

It also adds bonuses for Companies House accounts type (size) and for heavily regulated SIC sectors (aerospace, medical devices, pharma, auto parts). Tune the weights in the config after your first ten conversations: increase the signals that predicted real interest.

**A high score is a reason to research a company, not proof that they'll say yes.** Read the evidence before contacting anyone.

## Ground rules built in

- Respects `robots.txt` and uses a per-host delay, a page cap and a size cap. Only seed pages whose terms allow it.
- Uses a generic User-Agent, with no personal details in requests.
- Collects company-level data only: emails and phone numbers are redacted from evidence snippets, and no person-level data is extracted. Under UK GDPR, contacting individuals at companies (B2B outreach) still has rules, mainly legitimate interest and PECR for emails. Check them before any email campaign.
- APIs (Companies House, Brave) are used under their own terms and keys.

## Tests

```bash
python -m pytest -q venture/partner_scout/tests
```

The tests run fully offline: a local server plays a company website and the Companies House API. They cover robots.txt blocking, staying on-site, redaction, scoring, size and SIC bonuses, the full run, the report, pipeline status and safe re-runs. The live Companies House and Brave endpoints haven't been exercised with real keys yet. Check the first real run's output.
