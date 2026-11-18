# LIMINAL venture roadmap (drafted 2026-11-15)

**Goal:** a UK company whose product turns factory text (work orders, maintenance logs, supplier documents) into knowledge-graph links with evidence, and answers multi-hop impact and traceability questions exactly, on site. That product carries an Innovator Founder endorsement. LIMINAL is the reasoning core, and the research keeps going inside the company.

Four tracks run in parallel: **Understand**, **Research**, **Product**, **Business & visa**. Each phase ends with a **gate**: concrete evidence that decides whether you move on, or what you change.

---

## Phase 0 — Foundations (now → end of Dec 2026)

| Track | Do | Done when |
|---|---|---|
| Understand | Work through `docs/learn/LEARN_LIMINAL.md` (two-week plan) | You can draw the pipeline from memory and answer its §12 questions without notes |
| Research | Fix the Stage 6B collapse (S0 mention scores go to 0); run the approved 6B grid; commit the Stage 6 work | 6B valid ≥ 0.95 with learned entities on at least one supervision level |
| Research | Stage 6C: 3 seeds + test once for the best 6B setting vs soft GIN-max | The 6A advantage (LIMINAL > soft GIN-max in depth) holds or fails on 3 seeds. Either way it's reportable. |
| Business | **20 problem interviews** with manufacturing people (quality, CI, maintenance, digital roles). Ask about their last traceability or root-cause headache; don't pitch. | You can name the top 3 pains in their words, and who owns the budget |
| Business | Run `venture/partner_scout` weekly; shortlist 30 companies; get intros through your network, LinkedIn, Made Smarter / Catapult events | 30 shortlisted, 10 conversations booked |
| Visa | Consult a regulated immigration adviser (OISC-registered or a solicitor): timing of incorporation, which endorsing body, evidence they expect | You have a written plan with dates |
| Legal | **IP check** (see checklist below) | It's clear in writing who owns LIMINAL's code and weights |

**Gate 0:** at least 3 people in factories describe the same pain without prompting, *and* 6B works or has a clear fix. If the interviews point to a different pain, update the product, not the model.

---

## Phase 1 — Product proof (Jan → Mar 2027)

| Track | Do | Done when |
|---|---|---|
| Research → product | **Typed relations** (part-of, supplied-by, feeds, located-at, maintained-by) and **list answers** ("every affected node"), built on the per-slot reach probe | Exact on synthetic multi-relation graphs; ablations clean |
| Research → product | **Factory benchmark** — synthetic plants: BOMs, suppliers, lines and utilities, plus generated work-order text with aliases, typos and part-number variants | Benchmark frozen with a valid/test split; you score test once |
| Research | Compare LIMINAL on the factory benchmark against (a) an LLM extractor + BFS and (b) soft GIN-max | Results table. Ties are reportable; you're aiming for wins on aliases and depth |
| Research | **Preprint** (arXiv) — "learned exact reachability over graphs learned from text". Decide patents *before* publishing. | Posted. It gives you credibility for endorsers and hires. |
| Product | **Pilot kit**: Docker image that runs on a CPU on site; imports CSV/Excel/graph-database exports; proposes edges with source sentences; shows the answer path; read-only towards their systems | A one-command install demo on a laptop with no internet |
| Product | Incident-replay tool: give it only the documents that existed before a past event, and see whether the risk would have been flagged | Works on the synthetic plant |
| Business | Business plan (innovative / viable / scalable), 12-slide pitch deck, 24-month financial model | Reviewed by the adviser and one person from manufacturing |
| Business | **1–2 design-partner letters of intent** (free or low-cost pilot, anonymised data, shared success metric) | Signed |

**Gate 1:** at least 1 signed LOI and a pilot kit that runs on site. If 6B still can't resolve entities robustly, put a separate entity-resolution front end in the *pilot* only. LIMINAL stays the reasoner, and the learned version stays on the research track.

---

## Phase 2 — Endorsement + first pilot (Apr → Jun 2027)

| Track | Do | Done when |
|---|---|---|
| Visa | Apply to the endorsing body with the business plan, LOIs, demo and preprint. Prepare for the interview: you explain the technology yourself. | Endorsed |
| Visa | Visa application (English B2, maintenance funds, fees) | Visa granted |
| Product | Design partner 1: **shadow mode** on one line or product family; incident replays on their real past events | Proposed-edge precision measured by their engineers; ≥ 1 replay where the risk would have been flagged |
| Funding | Innovate UK Smart grant or similar; SEIS/EIS advance assurance before any angel round; Catapult collaboration | At least one application submitted |

**Gate 2:** endorsement plus measured pilot value, in the partner's own numbers.

---

## Phase 3 — Pilot to paid (Jul → Dec 2027)

- Turn partner 1 into a paid licence; sign partner 2 in a different sector (e.g. aerospace, then medical devices).
- First hire: a commercial or manufacturing-domain co-founder, or an engineer.
- Stage 7 research (reasoning beyond reachability), chosen by what pilots asked for.
- Prepare for the 12-month endorsement check-in: revenue, customers, jobs created, milestones met against the plan.

---

## Things you'll also need (checklist)

**Legal and IP**
- [ ] **Who owns LIMINAL?** The repo contains participant information sheets, so check whether any of this work was done at or for a university or employer. Their IP policy may claim it. Get it in writing, and assign the IP to the company when you incorporate.
- [ ] Open source or proprietary? A possible middle ground: publish the paper and benchmark, keep the product code closed.
- [ ] Dataset and dependency licences. ProsQA (from Meta's Coconut work) and other benchmarks: check whether their licences allow commercial use beyond research. Same for Python dependencies.
- [ ] Templates: mutual NDA, pilot / design-partner agreement, data-processing agreement (UK GDPR), software licence.
- [ ] Incorporation (UK Ltd), business bank account, accountant. Check timing with the adviser first, because the visa requires a *new* business.
- [ ] Insurance: professional indemnity, cyber.

**Trust and security (UK manufacturers will ask for these)**
- [ ] Cyber Essentials (cheap, often required by UK supply chains); consider Cyber Essentials Plus later.
- [ ] A one-page security note: runs on site, no data leaves the plant, read-only access, pinned model versions with hashes (the frozen-model manifest already does this).
- [ ] An evaluation pack: ablations, baseline comparisons, known limits. Honesty here is a sales asset.

**People**
- [ ] An advisor from manufacturing (retired quality or operations director), ideally with equity.
- [ ] A co-founder search. A commercial or industry partner complements your technical role, and endorsers look at team strength.
- [ ] Your own story: why you, why this, why now, in 60 seconds.

**Product basics**
- [ ] Name, domain and a simple website with a demo video (the factory lab is a start).
- [ ] Connectors: CSV/Excel first, then graph-database (Neo4j/RDF) exports, later ERP/MES exports.
- [ ] A demo UI: question box, answer, highlighted path, source sentences, approve/reject for proposed edges.

**Money**
- [ ] Your personal runway for 12–18 months, plus the visa's maintenance-fund requirement.
- [ ] Non-dilutive money first (Innovate UK, Catapult projects), then SEIS/EIS-eligible angels.

---

## The risks, in order

1. **Entity resolution from messy text (6B)** — the product claim depends on it. *Mitigation:* fix it first; use a separate front end for the pilot as a fallback.
2. **Factories won't share data** — *Mitigation:* on-site deployment, anonymised replays, synthetic plant demo first.
3. **"Why not an LLM plus a graph database?"** — *Mitigation:* the factory benchmark comparison in Phase 1; lead with exactness, auditability and running on site.
4. **Solo founder / founder can't explain the tech** — *Mitigation:* the learning guide now; an advisor and co-founder in Phases 0–1.
5. **Visa rules change** — *Mitigation:* the adviser, and keep the evidence (LOIs, preprint, pilot results) useful for other routes too.
