import { useState } from "react";
import { admin, type Suite, type TrustDay } from "../../lib/api";
import { count } from "./panels";
import { dayName, errText, Problem, usd, useLoad, when } from "./shared";
import "./dashboard.css";

const ABOUT: Record<string, [string, string]> = {
  decide: ["Conflicting figures (decide)", "13 Nigerian figures as different web sources state them, each asked two ways."],
  "decide-2": ["Conflicting figures (decide-2)", "The same questions, answered by the decide-2 model."],
  memory: ["Agent memory", "36 real coding-agent runs, with false “the tests pass now” claims added."],
  documents: ["Documents", "10 short made-up questions whose documents disagree. Runs on your OpenRouter credit; the cost is shown afterwards."],
};
const LABELS = [["trust", "Trust"], ["check", "Check"], ["unknown", "Unknown"]] as const;
const share = (n: number, of: number) => (of ? `${((n / of) * 100).toFixed(n && n < of ? 1 : 0)}%` : "–");

function SuiteCard({ s, busy, run, err }: { s: Suite; busy: string; run: () => void; err: string }) {
  const last = s.runs[0], [title, about] = ABOUT[s.suite] ?? [s.suite, ""];
  return (
    <section className="card suite">
      <h2>{title}</h2>
      {last ? <>
        <p className="score"><strong className={`big${last.trusted_wrong ? " bad" : ""}`}>{last.trusted_wrong}</strong>
          <span>wrong out of {count(last.trusted, "answer")} marked <b>Trust</b></span></p>
        <p><b>{last.correct} of {last.total}</b> right overall. The other {last.total - last.trusted} were marked Check or Unknown.</p>
        {last.version !== s.version && <p className="warn">The model file has changed since this run. Run it again.</p>}
      </> : <p className="none">Not run yet.</p>}
      <p className="dim small">{about}</p>
      {last && last.misses.length > 0 && <details><summary>Wrong answers ({last.total - last.correct})</summary>
        <div className="scroll"><table><thead><tr><th>Question</th><th>Expected</th><th>Got</th><th>Marked</th></tr></thead>
          <tbody>{last.misses.map((m, i) => <tr key={i}><td className="wrap">{m.question}</td><td>{m.expected}</td><td>{m.got}</td><td>{m.trusted ? "Trust" : "Check"}</td></tr>)}</tbody></table></div></details>}
      {s.runs.length > 1 && <details><summary>Earlier runs</summary>
        <div className="scroll"><table><thead><tr><th>When</th><th className="n">Right</th><th className="n">Trusted</th><th className="n">Trusted, wrong</th><th>Model file</th></tr></thead>
          <tbody>{s.runs.slice(1).map((r) => <tr key={r.ts}><td className="nowrap">{when(r.ts)}</td><td className="n">{r.correct} of {r.total}</td><td className="n">{r.trusted}</td><td className="n">{r.trusted_wrong}</td><td className="mono">{r.version}</td></tr>)}</tbody></table></div></details>}
      <div className="row foot"><button className={last ? "quiet" : "primary"} disabled={!!busy} onClick={run}>{busy === s.suite ? "Running…" : last ? "Run again" : `Ask ${s.questions} questions`}</button>
        {last && <span className="dim small">{when(last.ts)}, {last.seconds} s{last.cost_usd > 0 && `, cost ${usd(last.cost_usd)}`}</span>}</div>
      {err && <Problem text={err} />}
    </section>
  );
}

function Live({ days, models }: { days: TrustDay[]; models: Record<string, Omit<TrustDay, "date">> }) {
  const [at, setAt] = useState<number | null>(null);
  const all = (d: Omit<TrustDay, "date">) => d.trust + d.check + d.unknown;
  const total = days.reduce((n, d) => ({ trust: n.trust + d.trust, check: n.check + d.check, unknown: n.unknown + d.unknown }), { trust: 0, check: 0, unknown: 0 });
  if (!all(total)) return <p className="none">Nothing counted yet. Each charged answer is counted from now on.</p>;
  const d = at === null ? null : days[at];
  return (
    <>
      <ul className="legend">{LABELS.map(([k, name]) => <li key={k}><i className={k} />{name} <b>{share(total[k], all(total))}</b></li>)}</ul>
      <p className="read" aria-live="polite">{d ? <><b>{dayName(d.date)}</b> {all(d) ? LABELS.map(([k, name]) => `${name} ${share(d[k], all(d))}`).join(", ") + ` of ${count(all(d), "answer")}` : "no answers"}</> : <span className="dim">Point at a day to read it.</span>}</p>
      <div className="stack" role="slider" tabIndex={0} aria-label="Trust and check per day. Use the left and right arrow keys to read each day."
        aria-valuemin={0} aria-valuemax={days.length - 1} aria-valuenow={at ?? days.length - 1} aria-valuetext={d ? `${dayName(d.date)}: trust ${share(d.trust, all(d))}` : "No day selected"}
        onPointerLeave={() => setAt(null)} onKeyDown={(e) => { const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
          if (s) { e.preventDefault(); setAt((i) => Math.min(days.length - 1, Math.max(0, (i ?? days.length - 1) + s))); } }}>
        {days.map((x, i) => <div key={x.date} className={at === i ? "on" : ""} onPointerEnter={() => setAt(i)} onPointerDown={() => setAt(i)}>
          {[...LABELS].reverse().map(([k]) => x[k] > 0 && <i key={k} className={k} style={{ flexGrow: x[k] }} />)}</div>)}
      </div>
      <div className="ends"><span>{dayName(days[0].date)}</span><span>{dayName(days[days.length - 1].date)}</span></div>
      <details><summary>By model</summary><div className="scroll"><table><thead><tr><th>Model</th>{LABELS.map(([k, name]) => <th key={k} className="n">{name}</th>)}<th className="n">Answers</th></tr></thead>
        <tbody>{Object.entries(models).map(([m, n]) => <tr key={m}><td className="mono">{m.replace("liminal/", "")}</td>{LABELS.map(([k]) => <td key={k} className="n">{share(n[k], all(n))}</td>)}<td className="n">{all(n).toLocaleString()}</td></tr>)}</tbody></table></div></details>
      <details><summary>Show as a table</summary><div className="scroll"><table><thead><tr><th>Day</th>{LABELS.map(([k, name]) => <th key={k} className="n">{name}</th>)}</tr></thead>
        <tbody>{days.filter(all).reverse().map((x) => <tr key={x.date}><td>{dayName(x.date)}</td>{LABELS.map(([k]) => <td key={k} className="n">{x[k].toLocaleString()}</td>)}</tr>)}</tbody></table></div></details>
    </>
  );
}

export default function Quality() {
  const { data, error, reload } = useLoad(admin.quality, []);
  const [busy, setBusy] = useState(""), [err, setErr] = useState<{ suite: string; text: string } | null>(null);
  const run = async (suite: string) => {
    setBusy(suite); setErr(null);
    try { await admin.runQuality(suite); reload(); } catch (e) { setErr({ suite, text: errText(e) }); } finally { setBusy(""); }
  };
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  return (
    <div className="dash">
      <p className="lede">Questions with known answers, asked to the models this server runs. Run them after every update: a rise in wrong Trust answers means something broke.
        LIMINAL was developed with the figures and memory questions, so customers' accuracy can be lower than shown here.</p>
      <div className="bento quality">
        {data.suites.map((s) => <SuiteCard key={s.suite} s={s} busy={busy} run={() => run(s.suite)} err={err?.suite === s.suite ? err.text : ""} />)}
        <section className="card live"><h2>How customers' answers were marked, last 30 days</h2><Live days={data.live.daily} models={data.live.by_model} />
          <p className="dim small">This is not accuracy: nobody knows the right answers to customers' questions. Look into a sudden change. Days are in UTC; calls that cost nothing are not counted.</p></section>
      </div>
    </div>
  );
}
