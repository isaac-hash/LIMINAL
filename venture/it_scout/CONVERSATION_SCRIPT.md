# Conversation script — IT design partners (MSPs and IT operations teams)

**What these conversations are for:** learning, not selling. In the first call you want three things:
1. a **real, recent story** of the pain;
2. proof that they **already spend** time or money on it;
3. permission to **come back** with something to try.

If you pitch in the first ten minutes, you'll get polite lies instead of data.

**Three rules:**
- Ask about **the past** ("last time…"), never the hypothetical future ("would you use…?").
- **Talk about 20% of the time.** Silence is fine; let them fill it.
- Write down **numbers and exact words**: hours, £, number of systems, the phrase they used for the pain.

---

## 1. Outreach (you send these yourself)

**LinkedIn connection note** (300 characters max):

> Hi {first name}, I'm building tools that find the IT dependencies nobody wrote down (the ones buried in tickets and post-mortems). I'm talking to MSPs about how impact analysis really works today. Would you be open to a 20-minute chat? Not a sales call.

**Email** (to a named person at their *company* address, short, one question):

> **Subject:** How do you find out what breaks?
>
> Hi {first name},
>
> I'm Isaac, founder of Hylius, a small UK start-up working on IT dependency mapping. When a server, licence or supplier fails, the asset database rarely tells you everything that depends on it. The real answer is in old tickets, runbooks and engineers' heads.
>
> I'm speaking to MSPs like {company} to understand how you work this out today, and what it costs when you miss something. There's nothing to buy. I'd value 20 minutes of your experience, and I'm happy to share what I learn across the conversations.
>
> Would a short call next week work?
>
> Isaac · Founder, Hylius · M.Eng Electrical & Electronic Engineering (machine learning in electronics) · MSc Data Science & AI · 5 years as a software engineer · {link}

**Follow-up after 5 working days:** reply in the same thread.

> Hi {first name}, bumping this in case it got buried. Even 15 minutes would help. If someone else on your team owns impact analysis or the CMDB, I'd be grateful for a pointer.

Then stop. Two messages is the limit.

**Who to contact at an MSP:** the service delivery manager, head of operations, technical director, or the CMDB / ITSM lead. At small MSPs, the founder or MD. Avoid sales staff.

**UK rules for cold email:** to a *corporate* address (a Ltd or plc company) you can send B2B email without prior consent, but you must identify yourself and give an easy way to opt out. You also need a legitimate-interest basis under UK GDPR. Sole traders and partnerships need consent first. Keep a simple record of who you contacted and why. If you send at scale, check the ICO's guidance first.

---

## 2. The first call (20–25 minutes)

### Opening (2 min)

> Thanks for making time. I'm early: I'm trying to understand how teams like yours work out what's affected when something fails, before I build anything else. There are no wrong answers, and I won't try to sell you anything today. Is it OK if I take notes?

### Context (3 min)

1. "Tell me briefly about your setup: how many clients or environments, and roughly how many systems?"
2. "Which tools do you use for tickets, assets, monitoring? (ServiceNow, Halo, ConnectWise, Autotask, an RMM tool…)"
3. "Who owns the asset records or CMDB? How up to date would you say they are?" *(Listen for a laugh. That's a signal.)*

### The last incident: the core of the call (10 min)

4. **"Think of the last time something failed and the impact was bigger or different from what you expected. What happened?"**
   - "How did you find out what else was affected?"
   - "Who did you have to ask? How long did it take?"
   - "Was the dependency written down anywhere? Where did the knowledge actually live?"
   - "What did it cost: hours, SLA credits, an unhappy client?"
5. "When you plan a change, like patching, migrating or retiring a server, how do you check what depends on it today?"
6. "Has a change ever broken something nobody knew was connected? Tell me about that one."

### What they already do about it (4 min)

7. "Have you tried to fix this? Discovery tools, service mapping, documentation projects?" *(What happened, and why did it stall?)*
8. "If you have a CMDB or service map, what's in it that you trust, and what don't you trust?"
9. "Roughly how much time does your team spend each month working out impact or rebuilding documentation?"

### Buying reality (3 min)

10. "If a tool fixed this, who would decide to try it, and who'd sign off spending money?"
11. "What would it have to prove before you'd trust it with a client's environment?" *(Listen for: security, accuracy, no data leaving the site, audit trail.)*
12. "What's your biggest worry about AI tools touching client data?"

### Close (2 min)

> This has been really useful. I'm building something that reads tickets, runbooks and post-mortems, proposes the dependencies that are missing, with the sentence that proves each one, and then answers "what breaks if X fails?" with the exact path. Nothing goes into your records without a person approving it.
>
> Would you be open to me showing you an early version on synthetic data in a few weeks? And if it's useful, trying it on an anonymised export from one environment?

Then ask: **"Who else should I talk to?"** That one question doubles your pipeline.

---

## 3. What to listen for

| Good sign | Warning sign |
|---|---|
| A specific, recent story with numbers ("took two engineers a day", "£4k SLA credit") | Only general opinions ("dependencies are hard, yeah") |
| They've already tried to fix it (bought a tool, ran a documentation project) | "It's not really a problem for us" |
| They mention tickets, Slack or someone's memory as where the truth lives | Their live discovery tool already answers it, and they trust it |
| They ask *you* when they can try it | Polite interest with no next step |
| They offer an introduction | "Send me some info" (usually a soft no) |

**After 10 calls,** if fewer than 3 had a specific, costly story, the problem isn't strong enough in this segment. Try a different segment (in-house IT at mid-size firms, or the AML / ownership track) before building more.

---

## 4. The second meeting: demo and pilot proposal

**Demo (10 minutes, synthetic data):**
1. Show the asset database as given, with the dependencies they'd know about.
2. Load 30 synthetic tickets and post-mortems, and show the **proposed missing links**, each with its source sentence and a confidence level.
3. Approve two and reject one, live: the human stays in control.
4. Ask: "What breaks if the file server fails?" Show the answer, **the exact path**, and the evidence behind each link. Show one dependency left out because it's unverified.
5. Point out that it runs on a laptop and nothing leaves the machine.

**Pilot proposal (one page):**
- **Scope:** one client environment, an anonymised export of tickets (6–12 months) and asset records.
- **Duration:** 4–6 weeks, read-only, run on their premises or on a machine they control.
- **Their effort:** one export, plus about 2 hours of an engineer's time reviewing proposed links.
- **Success measures, agreed up front:**
  - the share of proposed links their engineer confirms as correct;
  - genuinely new dependencies found;
  - at least one **incident replay** ("given only the tickets from before incident X, would it have flagged the risk?");
  - time saved per impact assessment.
- **What they get:** the enriched dependency map, the report, and preferential terms if it becomes a product.
- **What you get:** feedback, permission to publish an anonymised case study, and a letter of intent if the measures are met.

---

## 5. Hard questions, with honest answers

| They ask | You answer |
|---|---|
| "ServiceNow Service Mapping / our monitoring already does this." | "Those discover dependencies from network traffic and agents. They're good at live connections. What they can't see is what's only written down: a manual process, a licence tied to one server, a report that depends on a spreadsheet. That's where incidents surprise people. We add those, with evidence, to the map you already have." |
| "Why not just run a graph query?" | "On a complete, correct graph, a graph query is perfect, and we use one to double-check every answer. The problem is that the graph isn't complete. Our work is finding the missing links in text and making each answer traceable." |
| "Is this ChatGPT on my client data?" | "No. The reasoning engine is a small model that runs on your hardware, with no data sent anywhere. If language models are used for reading text in a pilot, they run locally or not at all. Your choice, in writing." |
| "How accurate is it?" | "That's what the pilot measures, on your data, with your engineer as the judge. Nothing is added without approval, and every answer shows its path, so a wrong link is visible, not hidden." |
| "You're a one-person company." | "Yes, and that's why I'm starting with a small, read-only, measurable pilot rather than asking you to buy anything. If it doesn't help, you've spent two hours." |
| "What about security?" | "Read-only, on your machine, anonymised export, deleted after the pilot. Cyber Essentials is in progress, and I'm happy to sign your NDA." *(Only say "in progress" once it's true.)* |

---

## 6. Notes template (one per call)

```text
Company / person / role:                       Date:
Setup (clients, systems, tools):
Last incident story (what, how found, time, cost, where knowledge lived):
Change-planning today:
What they've tried + why it stalled:
Quote of the call (exact words):
Decision maker / budget owner:
Trust requirements:
Score 1-5:  pain ___  urgency ___  access to data ___  willingness to pilot ___
Next step agreed:                              Intros offered:
```

Track every call in the scout's pipeline:

```bash
python venture/it_scout/scout_it.py mark web:their-domain.co.uk contacted --notes "call 2026-11-20, score 4/5/3/4"
```

## 7. Don'ts

- Don't claim results you haven't measured on real data. Say "on synthetic benchmarks" where that's the truth.
- Don't say "AI that understands your infrastructure". Say "finds missing dependencies and shows its evidence".
- Don't ask "would you pay for this?" Ask what they've paid for before.
- Don't send more than two messages to anyone who hasn't replied.
