# Accounts-payable demo: standard three-way match, with LIMINAL as an add-on

Upload one order's paperwork as PDFs, Word files, photos, scans or CSV. Typical documents are the purchase order,
goods-received note, invoice, waybill, supplier WhatsApp and stock register.

1. **Read.** A vision-capable LLM (DeepSeek v4.1 Flash) transcribes each document. A stock-register CSV is imported
   directly instead. The reader only transcribes; it decides nothing.
2. **Standard three-way match** (`ap/standard.py`). This is the process ERP/AP software runs. It uses the PO, receipt
   and invoice, and checks document identity, duplicates, missing receipt, invoice arithmetic, unordered items,
   rejected goods, quantities, and price and freight against a tolerance policy ($15 / 1% by default). The result
   is a verdict such as `APPROVED`, `HOLD_QUANTITY_VARIANCE` or `REJECT_DUPLICATE_INVOICE`, with reasons.
3. **LIMINAL add-on** (`ap/reconcile.py` and `combine` in `ap/app.py`, can be switched off). It uses all the
   paperwork, including waybills, messages and the stock register. It plugs in at two points:
   - **held invoices:** cleared and short-paid only if LIMINAL labels every figure `trust`;
   - **approved invoices:** held if LIMINAL disagrees with the amount or flags any figure.

## When it helps (see `eval/RESULTS.md`)

- **Reliable, ERP-recorded receipts.** On an independent public benchmark (500 cases, 1,500 documents), the
  standard match alone got 498/500 verdicts right, with no wrong payments. LIMINAL has nothing to add there.
- **Informal paperwork, where the receipt itself may be wrong or missing.** In our synthetic study, LIMINAL added to
  the standard match:
  - cut clerk work by about half;
  - removed nearly all silent wrong payments.

  This still needs confirming on real orders.

## Run it (Windows, from the LIMINAL folder)

```
cd demos\accounts_payable
pip install fastapi uvicorn python-multipart pypdf pillow reportlab python-docx
set OPENROUTER_API_KEY=...                      (in your own terminal only; never commit it)
python -m uvicorn ap.app:app --port 8090
```

Open http://127.0.0.1:8090, click a sample order and tick or untick "LIMINAL add-on" to compare. Reads are cached in
`.cache/`, so a repeat costs nothing. To call your LIMINAL API like a customer, set
`LIMINAL_BASE_URL=http://127.0.0.1:8088/v1` (and `LIMINAL_API_KEY`); otherwise the engine in this repo is used.

## Tests and evaluations

```
python -m pytest -q tests                                        (no LLM calls)
python demos\accounts_payable\eval\standard_vs_liminal.py        (150 study orders, cached reads)
python demos\accounts_payable\eval\sensitivity.py                (error levels, no LLM calls)
python demos\accounts_payable\eval\bench_hf.py score             (public benchmark; `read` first, about $0.55)
```

The benchmark documents go in `DATA/three_way_hf/` (fetch script there). They are MIT-licensed and come from
huggingface.co/datasets/DevLCodes/three-way-matching-dataset.

## Sample orders

| Order | Standard match | With LIMINAL |
|---|---|---|
| 01 Clean | APPROVED, pay | confirmed |
| 02 Short delivery billed in full | HOLD_QUANTITY_VARIANCE | cleared: pay for 95 bags delivered, hold back N295,000 |
| 03 Raised price, smudged waybill | HOLD (price, missing receipt line) | still held: price dispute needs a person |
| 04 Scanned invoice, extra item | HOLD_UNORDERED_ITEM | still held |

`RELIABILITY` in `ap/reconcile.py` sets how often each kind of document is right. The defaults are from our study;
a company should measure its own from past audits.
