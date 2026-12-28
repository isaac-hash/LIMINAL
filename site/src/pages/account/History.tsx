import { Fragment, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { account, type AccountKey, type FactRow, type RequestRow } from "../../lib/api";
import { errText, Problem, usd, useLoad, when } from "./shared";

const keyName = (k: AccountKey) => `${k.label}${k.hint ? ` (…${k.hint})` : ""}${k.active ? "" : ", revoked"}`;

/** "Load more" for a cursor-paged list. */
function More({ load }: { load: () => Promise<void> }) {
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const go = async () => { setBusy(true); setErr(""); try { await load(); } catch (e) { setErr(errText(e)); } finally { setBusy(false); } };
  return <>{err && <Problem text={err} />}<button className="quiet" onClick={go} disabled={busy}>{busy ? "Loading…" : "Load more"}</button></>;
}

function Requests({ keyId }: { keyId: string }) {
  const { data, setData, error, reload } = useLoad(() => account.requests(keyId, null), [keyId]);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  if (!data.requests.length) return <p className="dim">No charged requests{keyId ? " with this key" : ""} yet.</p>;
  const notes = (r: RequestRow) => [r.documents && `${r.documents} document${r.documents === 1 ? "" : "s"}`, r.verify && "verified", r.byok && "your own upstream key"].filter(Boolean).join(", ");
  return (
    <>
      <div className="scroll"><table><thead><tr><th>Time</th><th>Model</th><th>Key</th><th>Details</th><th>Request id</th><th className="n">Charged</th></tr></thead>
        <tbody>{data.requests.map((r) => <tr key={r.id}><td className="nowrap">{when(r.ts)}</td><td className="mono">{r.model}</td><td>{r.key}</td>
          <td>{notes(r) || "–"}</td><td className="mono dim">{r.request_id || "–"}</td><td className="n">{usd(r.charged_usd)}</td></tr>)}</tbody></table></div>
      {data.next != null && <More load={async () => {
        const p = await account.requests(keyId, data.next); setData({ requests: [...data.requests, ...p.requests], next: p.next }); }} />}
      <p className="dim small">Completed, charged calls. Refused or failed calls cost nothing and are not listed, and request contents are never stored.</p>
    </>
  );
}

function Fact({ keyId, fact }: { keyId: string; fact: FactRow }) {
  const { data, error, reload } = useLoad(() => account.memoryFact(keyId, fact.namespace, fact.key), []);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  const { current, records } = data;
  return (
    <div className="fact">
      <p><strong>{current.value ?? "No current value"}</strong> <span className={`badge ${current.decision}`}>{current.decision.toUpperCase()}</span> <span className="dim">{current.why}</span></p>
      <ol>{records.map((r) => <li key={r.id}><span className="dim mono">{r.step != null ? `step ${r.step}` : `#${r.id}`}</span><span className="mono">{r.source}</span>
        <span>{r.value}{r.quote && <q>{r.quote}</q>}</span></li>)}</ol>
    </div>
  );
}

function Memory({ keyId }: { keyId: string }) {
  const { data, setData, error, reload } = useLoad(() => account.memory(keyId, 0), [keyId]);
  const [open, setOpen] = useState("");
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  if (!data.facts.length) return <p className="dim">Nothing recorded with this key yet.</p>;
  return (
    <>
      <div className="scroll"><table><thead><tr><th>Fact</th><th>Namespace</th><th className="n">Records</th><th>Last recorded</th></tr></thead>
        <tbody>{data.facts.map((f) => {
          const id = JSON.stringify([f.namespace, f.key]), on = open === id;
          return <Fragment key={id}>
            <tr><td><button className="link mono" aria-expanded={on} onClick={() => setOpen(on ? "" : id)}>{on ? "▾" : "▸"} {f.key}</button></td>
              <td className="mono">{f.namespace}</td><td className="n">{f.records.toLocaleString()}</td><td className="nowrap">{when(f.last_recorded)}</td></tr>
            {on && <tr className="open"><td colSpan={4}><Fact keyId={keyId} fact={f} /></td></tr>}
          </Fragment>;
        })}</tbody></table></div>
      {data.next != null && <More load={async () => {
        const p = await account.memory(keyId, data.next!); setData({ facts: [...data.facts, ...p.facts], next: p.next }); }} />}
    </>
  );
}

export default function History() {
  const [q, setQ] = useSearchParams();
  const memory = q.get("tab") === "memory", chosen = q.get("key") ?? "";
  const { data, error, reload } = useLoad(account.keys, []);
  const go = (tab: string, key: string) => setQ({ ...(tab ? { tab } : {}), ...(key ? { key } : {}) }, { replace: true });
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  // memory is separate per key, so that tab always has one key selected
  const keyId = data.keys.some((k) => k.id === chosen) ? chosen : memory ? data.keys[0]?.id ?? "" : "";
  return (
    <>
      <h1>History</h1>
      <div className="filters">
        <div className="tabs" role="group" aria-label="Kind of history">
          <button aria-pressed={!memory} onClick={() => go("", chosen)}>Requests</button>
          <button aria-pressed={memory} onClick={() => go("memory", chosen)}>Memory</button>
        </div>
        {data.keys.length > 0 && <label>Key <select value={keyId} onChange={(e) => go(memory ? "memory" : "", e.target.value)}>
          {!memory && <option value="">All keys</option>}
          {data.keys.map((k) => <option key={k.id} value={k.id}>{keyName(k)}</option>)}</select></label>}
      </div>
      <section className="panel">
        {data.keys.length === 0 ? <p className="dim">You have no API keys yet. <Link to="/keys">Create one</Link> to start.</p>
          : memory ? <Memory key={keyId} keyId={keyId} /> : <Requests keyId={keyId} />}
      </section>
    </>
  );
}
