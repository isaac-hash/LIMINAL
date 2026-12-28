import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, demo, type DecideResult, type DemoCase, type DemoStep, type MemoryFact } from "../../lib/api";
import "./demo.css";

// Live demo of liminal/decide and agent memory against this server, without a key. The examples come from the server
// (liminal_api/demo.py), which runs only those; every answer on the page comes from a real call.

const fmt = (n: number) => n.toLocaleString("en-GB", { maximumFractionDigits: 0 });
const Badge = ({ v }: { v: string }) => <span className={`badge ${v}`}>{v.toUpperCase()}</span>;
const errText = (e: unknown) => e instanceof ApiError ? `${e.status}: ${e.message}` : e instanceof Error ? e.message : String(e);

function DecidePanel({ cases }: { cases: DemoCase[] }) {
  const [caseId, setCaseId] = useState(cases[0].id);
  const [res, setRes] = useState<{ out: DecideResult; ms: number } | null>(null);
  const [busy, setBusy] = useState(false), [err, setErr] = useState(""), [raw, setRaw] = useState(false);
  const c = cases.find((x) => x.id === caseId)!;
  useEffect(() => { setRes(null); setErr(""); }, [caseId]);
  const run = async () => {
    setBusy(true); setErr("");
    try { const t = performance.now(); const out = await demo.decide(c.id); setRes({ out, ms: performance.now() - t }); }
    catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const d = res?.out.decisions[0];
  return (
    <section className="panel">
      <header><span className="kicker">01 · liminal/decide</span><h2>Which figure do you believe?</h2></header>
      <div className="tabs">{cases.map((x) => (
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

function MemoryPanel({ steps }: { steps: DemoStep[] }) {
  const [pos, setPos] = useState(0);
  const [log, setLog] = useState<{ step: DemoStep; facts?: MemoryFact[]; ms?: number }[]>([]);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const next = async () => {
    if (pos >= steps.length) return;
    setBusy(true); setErr("");
    try {
      // run the next records up to and including the next question, so one click tells one beat of the story
      let i = pos; const added: typeof log = [];
      while (i < steps.length) {
        const s = steps[i++];
        if (s.kind === "record") added.push({ step: s });
        else { const t = performance.now(); const r = await demo.memory(i - 1); added.push({ step: s, facts: r.facts, ms: performance.now() - t }); break; }
      }
      setLog((l) => [...l, ...added]); setPos(i);
    } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const reset = () => { setPos(0); setLog([]); setErr(""); };
  const label = useMemo(() => {
    const s = steps[pos];
    if (!s) return "Done";
    const upto = steps.slice(pos).findIndex((x) => x.kind === "ask");
    const recs = steps.slice(pos, pos + upto).filter((x) => x.kind === "record").length;
    return recs ? `Record ${recs} step${recs > 1 ? "s" : ""}, then ask →` : "Ask memory →";
  }, [pos, steps]);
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
        <button className="run" onClick={next} disabled={busy || pos >= steps.length}>{busy ? "Working…" : label}</button>
        {log.length > 0 && <button className="link" onClick={reset}>Start again</button>}
      </div>
      {err && <p className="err">{err}</p>}
      <p className="foot">On 36 real SWE-bench agent runs, right after a false "tests pass" claim: newest-note-wins memory was right 8% of the time, LIMINAL 100%.</p>
    </section>
  );
}

export default function Demo() {
  const [examples, setExamples] = useState<{ decide: DemoCase[]; memory: DemoStep[] } | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { demo.examples().then(setExamples).catch((e) => setErr(errText(e))); }, []);
  return (
    <div className="demo">
      <nav><Link to="/" className="brand">LIMINAL</Link><span className="dim">Live demo</span>
        <span className={`status ${examples ? "up" : err ? "down" : ""}`}>{examples ? "API connected" : err ? "API not reachable" : "…"}</span>
        <Link to="/guide" className="key">Docs</Link>
        <Link to="/keys" className="key">Get an API key →</Link></nav>
      <h1>Watch it decide.</h1>
      <p className="lede">Live calls to this server, no key needed. A cheap model or an agent's tools supply the claims; LIMINAL decides what to believe
        and says whether it is safe to act: <Badge v="trust" /> act on it, <Badge v="check" /> confirm first.</p>
      {err && <p className="err">The demo could not load. {err}</p>}
      {examples && <><DecidePanel cases={examples.decide} /><MemoryPanel steps={examples.memory} /></>}
    </div>
  );
}
