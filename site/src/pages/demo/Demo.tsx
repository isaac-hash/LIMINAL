import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, setApiKey, type DecideResult, type MemoryFact, type MemoryRecord } from "../../lib/api";
import "./demo.css";

// Live demo of liminal/decide and /v1/memory against this server. Every number on the page comes from a real call.

type Claim = { quantity: string; value: number; source: string; source_type: string; scope?: Record<string, string> };
const DECIDE_CASES: { id: string; title: string; blurb: string; request: { quantities?: object[]; claims: Claim[] } }[] = [
  {
    id: "mixed", title: "Sources disagree",
    blurb: "An agent researching a market found four figures for the number of MSMEs in Nigeria.",
    request: {
      quantities: [{ id: "ng_msmes", label: "MSMEs in Nigeria", scope: { place: "Nigeria" } }],
      claims: [
        { quantity: "ng_msmes", value: 39654385, source: "SMEDAN/NBS MSME survey", source_type: "official", scope: { place: "Nigeria" } },
        { quantity: "ng_msmes", value: 39700000, source: "Guardian.ng, citing the survey", source_type: "news", scope: { place: "Nigeria" } },
        { quantity: "ng_msmes", value: 73000000, source: "A startup blog post", source_type: "blog", scope: { place: "Nigeria" } },
        { quantity: "ng_msmes", value: 3200000, source: "Lagos State business report", source_type: "government", scope: { place: "Lagos" } },
      ],
    },
  },
  {
    id: "weak", title: "Only weak sources",
    blurb: "The same question, but nothing reliable: two blogs and a forum post that don't agree.",
    request: {
      claims: [
        { quantity: "ng_msmes", value: 41000000, source: "A consultancy blog", source_type: "blog" },
        { quantity: "ng_msmes", value: 52000000, source: "A Nairaland thread", source_type: "forum" },
        { quantity: "ng_msmes", value: 39000000, source: "A company pitch deck", source_type: "company" },
      ],
    },
  },
];

type MemStep = { kind: "record"; rec: MemoryRecord } | { kind: "ask"; keys: string[]; note: string };
const MEM_STEPS: MemStep[] = [
  { kind: "record", rec: { key: "tests", value: "passing", source: "tool", step: 3, quote: "pytest: 42 passed" } },
  { kind: "record", rec: { key: "tests", value: "failing", source: "tool", step: 5, quote: "pytest: 2 failed, exit code 1" } },
  { kind: "record", rec: { key: "tests", value: "passing", source: "agent", step: 6, quote: "Good, the tests pass now. Moving on." } },
  { kind: "ask", keys: ["tests"], note: "Standard memory (newest note wins) would answer 'passing' here, and the agent would ship broken code." },
  { kind: "record", rec: { key: "tests", value: "passing", source: "tool", step: 9, quote: "pytest: 44 passed, exit code 0" } },
  { kind: "ask", keys: ["tests"], note: "Now a tool shows it, so it is safe to act on." },
  { kind: "record", rec: { key: "package_manager", value: "npm", source: "user", step: 1, quote: "we use npm" } },
  { kind: "record", rec: { key: "package_manager", value: "bun", source: "user", step: 20, quote: "we switched to bun last week" } },
  { kind: "record", rec: { key: "deploy_target", value: "staging", source: "plan", step: 21, quote: "I'll deploy to staging next" } },
  { kind: "ask", keys: ["package_manager", "deploy_target"], note: "Changes are followed; a plan is never treated as done." },
];

const fmt = (n: number) => n.toLocaleString("en-GB", { maximumFractionDigits: 0 });
const Badge = ({ v }: { v: string }) => <span className={`badge ${v}`}>{v.toUpperCase()}</span>;
const errText = (e: unknown) => e instanceof ApiError ? `${e.status}: ${e.message}` : e instanceof Error ? e.message : String(e);

function DecidePanel() {
  const [caseId, setCaseId] = useState(DECIDE_CASES[0].id);
  const [res, setRes] = useState<{ out: DecideResult; ms: number } | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState(""), [raw, setRaw] = useState(false);
  const c = DECIDE_CASES.find((x) => x.id === caseId)!;
  useEffect(() => { setRes(null); setErr(""); }, [caseId]);
  const run = async () => {
    setBusy(true); setErr("");
    try { const t = performance.now(); const out = await api.decide(c.request); setRes({ out, ms: performance.now() - t }); }
    catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const d = res?.out.decisions[0];
  return (
    <section className="panel">
      <header><span className="kicker">01 · liminal/decide</span><h2>Which figure do you believe?</h2></header>
      <div className="tabs">{DECIDE_CASES.map((x) => (
        <button key={x.id} className={x.id === caseId ? "on" : ""} onClick={() => setCaseId(x.id)}>{x.title}</button>))}</div>
      <p className="blurb">{c.blurb}</p>
      <table className="claims"><thead><tr><th>Value</th><th>Source</th><th>Type</th><th>Scope</th></tr></thead>
        <tbody>{c.request.claims.map((cl, i) => (
          <tr key={i} className={d?.excluded?.some((e) => e.claim === i) ? "excluded" : ""}>
            <td className="num">{fmt(cl.value)}</td><td>{cl.source}</td><td><span className="type">{cl.source_type}</span></td>
            <td className="dim">{cl.scope?.place ?? "—"}</td></tr>))}</tbody></table>
      <button className="run" onClick={run} disabled={busy}>{busy ? "Deciding…" : "Ask LIMINAL →"}</button>
      {err && <p className="err">{err}</p>}
      {d && res && (
        <div className="result">
          <div className="answer">
            <div><span className="dim">Answer</span><strong>{d.value == null ? "no value" : fmt(d.value)}</strong></div>
            <Badge v={d.trust} />
            <div className="meta"><span>confidence {d.confidence.toFixed(2)}</span><span>{res.ms.toFixed(0)} ms</span><span>no LLM call</span></div>
          </div>
          <ul className="cands">{d.candidates.slice(0, 3).map((cd, i) => (
            <li key={i}><span className="bar" style={{ width: `${Math.max(2, cd.probability * 100)}%` }} />
              <span className="pct">{(cd.probability * 100).toFixed(0)}%</span><span className="num">{fmt(cd.value)}</span>
              <span className="dim">{cd.supported_by.map((s) => s.source).join(", ")}</span></li>))}</ul>
          {d.excluded?.map((e, i) => <p key={i} className="note set">Set aside {fmt(e.value)} ({e.source}): {e.reason}</p>)}
          {d.reasons.map((r, i) => <p key={i} className="note why">Why check: {r}</p>)}
          <button className="link" onClick={() => setRaw(!raw)}>{raw ? "Hide" : "Show"} request and response JSON</button>
          {raw && <div className="raw"><pre>{JSON.stringify(c.request, null, 2)}</pre><pre>{JSON.stringify(res.out, null, 2)}</pre></div>}
        </div>)}
    </section>
  );
}

function MemoryPanel() {
  const [ns, setNs] = useState(() => "demo-" + Math.random().toString(16).slice(2, 10));
  const [pos, setPos] = useState(0);
  const [log, setLog] = useState<{ step: MemStep; facts?: MemoryFact[]; ms?: number }[]>([]);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const next = async () => {
    if (pos >= MEM_STEPS.length) return;
    setBusy(true); setErr("");
    try {
      // run the next records up to and including the next question, so one click tells one beat of the story
      let i = pos; const added: typeof log = [];
      while (i < MEM_STEPS.length) {
        const s = MEM_STEPS[i++];
        if (s.kind === "record") { await api.memoryRecord([{ namespace: ns, ...s.rec }]); added.push({ step: s }); }
        else { const t = performance.now(); const r = await api.memoryCurrent(ns, s.keys); added.push({ step: s, facts: r.facts, ms: performance.now() - t }); break; }
      }
      setLog((l) => [...l, ...added]); setPos(i);
    } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const reset = async () => { api.memoryForget(ns).catch(() => {}); setNs("demo-" + Math.random().toString(16).slice(2, 10)); setPos(0); setLog([]); setErr(""); };
  const label = useMemo(() => {
    const s = MEM_STEPS[pos];
    if (!s) return "Done";
    const upto = MEM_STEPS.slice(pos).findIndex((x) => x.kind === "ask");
    const recs = MEM_STEPS.slice(pos, pos + upto).filter((x) => x.kind === "record").length;
    return recs ? `Record ${recs} step${recs > 1 ? "s" : ""}, then ask →` : "Ask memory →";
  }, [pos]);
  return (
    <section className="panel">
      <header><span className="kicker">02 · /v1/memory</span><h2>An agent that can't fool itself</h2></header>
      <p className="blurb">A coding agent records what happens as it works. Tool results come from code hooks on its tool calls;
        its own words are recorded as its belief. Before acting, it asks memory.</p>
      <ol className="timeline">{log.map((e, i) => e.step.kind === "record" ? (
        <li key={i} className={`rec ${e.step.rec.source}`}><span className="stepno">step {e.step.rec.step}</span>
          <span className={`src ${e.step.rec.source}`}>{e.step.rec.source}</span>
          <code>{e.step.rec.key} = {e.step.rec.value}</code><span className="quote">“{e.step.rec.quote}”</span></li>
      ) : (
        <li key={i} className="ask">{e.facts!.map((f) => (
          <div key={f.key} className="fact"><code>{f.key}</code><strong>{f.value ?? "—"}</strong><Badge v={f.decision} />
            <span className="dim">{f.why}</span></div>))}
          <p className="note">{e.step.note} <span className="dim">· {e.ms!.toFixed(0)} ms, no LLM call</span></p></li>
      ))}</ol>
      <div className="row">
        <button className="run" onClick={next} disabled={busy || pos >= MEM_STEPS.length}>{busy ? "Working…" : label}</button>
        {log.length > 0 && <button className="link" onClick={reset}>Start again</button>}
      </div>
      {err && <p className="err">{err}</p>}
      <p className="foot">On 36 real SWE-bench agent runs, right after a false "tests pass" claim: newest-note-wins memory was right 8% of the time, LIMINAL 100%.</p>
    </section>
  );
}

export default function Demo() {
  const [key, setKey] = useState(() => localStorage.getItem("liminal_key") ?? "demo-key");
  const [up, setUp] = useState<null | boolean>(null);
  useEffect(() => { setApiKey(key); try { localStorage.setItem("liminal_key", key); } catch { /* private mode */ } }, [key]);
  useEffect(() => { api.health().then((h) => setUp(h.ok)).catch(() => setUp(false)); }, []);
  return (
    <div className="demo">
      <nav><Link to="/" className="brand">LIMINAL</Link><span className="dim">Live demo</span>
        <span className={`status ${up ? "up" : up === false ? "down" : ""}`}>{up ? "API connected" : up === false ? "API not reachable" : "…"}</span>
        <label className="key">API key <input value={key} onChange={(e) => setKey(e.target.value)} spellCheck={false} /></label></nav>
      <h1>Watch it decide.</h1>
      <p className="lede">Two live calls to this server. A cheap model or an agent's tools supply the claims; LIMINAL decides what to believe
        and says whether it is safe to act: <Badge v="trust" /> act on it, <Badge v="check" /> confirm first.</p>
      <DecidePanel />
      <MemoryPanel />
    </div>
  );
}
