# Does LIMINAL improve accounts payable built the normal way? (2026-12-24)

Baseline: the standard three-way match used by ERP/AP software. It uses only the PO, the goods-received note (GRN)
and the invoice. For each invoice line, the line must be on the PO, must have a receipt, the invoice quantity must
not exceed the received quantity, and the invoice price must be within 2% of the PO price. A clean invoice is paid
automatically; any exception blocks it for a clerk. LIMINAL is added at two points:

- **B, clears exceptions:** on blocked invoices, LIMINAL weighs every document (also waybill, supplier WhatsApp,
  stock register). If every figure is `trust`, its amount is paid; otherwise the invoice goes to the clerk.
- **C, audits payments:** on invoices the rules would pay, a payment is held if LIMINAL disagrees or labels any
  figure `check`.
- **D** = B and C together.

Clerks are assumed to resolve what they see correctly. This is optimistic for every arm equally.

## 1. The 150 study orders, real DeepSeek reads (`standard_vs_liminal.py`, no new spend)

| | paid automatically | wrong payments | overpaid (N) | clerk touches |
|---|---|---|---|---|
| A standard three-way match | 28 (19%) | 3 | 2,603,900 | 122 |
| B + LIMINAL clears exceptions | 60 (40%) | 3 | 2,603,900 | 90 |
| C + LIMINAL audits payments | 25 (17%) | **0** | 0 | 125 |
| **D + LIMINAL both** | **57 (38%)** | **0** | **0** | **93** |
| E DeepSeek alone, all documents (the "AI agent" approach) | 149 (99%) | 39 | 5,793,750 | 1 |

- LIMINAL labelled every figure `trust` on 32 of the 122 blocked invoices, and all 32 amounts were right.
- The audit held exactly the 3 wrong payments the rules let through, with no false holds.
- The standard match blocked 81% of these orders. Surveys put the average at about 14% (Quadient 2026), so this
  paperwork is much messier than typical. Hence part 2.

## 2. Realistic error levels, perfect reading (`sensitivity.py`, 600 orders per level)

Per 1,000 invoices:

| paperwork | standard exception rate | A touchless / wrong / touches | D (+LIMINAL both) touchless / wrong / touches |
|---|---|---|---|
| clean (near survey average) | 20% | 80% / 10.0 / 198 | **92% / 1.7 / 83** |
| typical-messy | 37% | 63% / 13.3 / 368 | **82% / 3.3 / 180** |
| messy | 66% | 34% / 20.0 / 660 | **56% / 1.7 / 437** |
| study level | 83% | 17% / 21.7 / 827 | **39% / 6.7 / 612** |

- **Clearing exceptions (B)** cut clerk touches by 54-63% at the realistic levels (clean, typical-messy). It adds
  about 2 wrong payments per 1,000.
- **Auditing (C)** removed nearly every silent wrong payment, for example 10 per 1,000 down to 0 on clean paperwork,
  for about 10 extra touches per 1,000. Those extra touches are mostly the wrong ones it catches.
- The benefit shrinks as paperwork gets messier: LIMINAL can only clear what the extra documents settle.

## Reading

LIMINAL does not replace the three-way match. It slots into two places the standard process already has:

1. the exception queue, where it resolves the invoices that a clerk would otherwise settle by chasing waybills and
   supplier messages;
2. a pre-payment check, where it catches the payments the rules approve when the GRN itself is wrong.

An LLM given all the documents does neither safely. It pays nearly everything and is wrong on about a quarter of
orders, with no signal for which ones.

## Limits

- **Synthetic data.** The orders and their error patterns are ours, and part 2 assumes perfect reading. The next
  step is 20-50 real orders.
- **Reliabilities.** LIMINAL is told each document type's reliability. A company would need to measure these from
  its own past audits.
- **Optimistic clerks.** Assuming clerks are always right flatters the arms with more touches (A).

## 3. Independent benchmark: DevLCodes three-way-matching dataset (Hugging Face, MIT, 2026-11)

`bench_hf.py`. 500 test cases (1,500 documents: Word, vector PDF, scanned PDF/JPG/PNG with stamps and handwritten
dock notes), 13 scenarios, labelled verdicts under a stated AP policy ($15 / 1% tolerance). Built by someone else, so
not shaped for LIMINAL. DeepSeek v4.1 Flash read every document ($0.54 in total); the standard matcher (`ap/standard.py`)
applied the policy.

| | result |
|---|---|
| verdict accuracy | **498 / 500 (99.6%)** |
| wrong payments (approved when it should stop) | 0 |
| wrongly held (should have paid) | 2: the reader returned no lines from two scanned POs; a re-read would fix it |

Every scenario was 100% except the two misreads (exact match 109/110, properly billed partial 29/30).

**LIMINAL has nothing to add here.** Each case has one PO, one receipt and one invoice, and the receipt is treated
as the system of record. So every discrepancy is a rule violation that the standard checks catch by definition.
There are no competing witnesses with uneven reliability to weigh.

## What the three studies say together

- **Where receipts are reliable and recorded in an ERP** (benchmark 3, and most Western AP), standard
  three-way matching plus an LLM reader is enough. LIMINAL is not needed.
- **Where the receipt evidence itself is uncertain**: no GRN or a wrong one, with handwritten waybills, supplier
  WhatsApp messages and stock books as the other evidence (studies 1-2). Here LIMINAL added to the standard
  pipeline cleared about half of the blocked invoices and caught the wrong payments the rules let through.
- So the market is businesses with informal paperwork (e.g. Nigerian SMEs, distributors, construction supply), not
  ERP-driven AP teams. Whether that setting looks like studies 1-2 can only be settled with real orders from such
  businesses.
