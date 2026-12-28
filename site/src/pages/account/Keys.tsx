import { useState, type FormEvent } from "react";
import { account, type AccountKey } from "../../lib/api";
import { errText, Problem, usd, useLoad, when } from "./shared";

function NewKey({ value, done }: { value: string; done: () => void }) {
  const [copied, setCopied] = useState<"" | "yes" | "no">("");
  const copy = () => navigator.clipboard.writeText(value).then(() => setCopied("yes"), () => setCopied("no"));
  return (
    <section className="panel fresh" role="status">
      <h2>Copy your new key now</h2>
      <p>It is shown only this once. If you lose it, revoke it and create another.</p>
      <div className="row"><code>{value}</code><button className="primary" onClick={copy}>{copied === "yes" ? "Copied" : "Copy"}</button><button className="quiet" onClick={done}>I have saved it</button></div>
      {copied === "no" && <p className="err">The browser blocked copying. Select the key and copy it by hand.</p>}
    </section>
  );
}

function KeyRow({ k, changed }: { k: AccountKey; changed: () => void }) {
  const [mode, setMode] = useState<"" | "rename" | "revoke">(""), [label, setLabel] = useState(k.label);
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const run = async (f: () => Promise<unknown>) => {
    setBusy(true); setErr("");
    try { await f(); setMode(""); changed(); } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  const cancel = <button type="button" className="quiet" onClick={() => { setMode(""); setErr(""); setLabel(k.label); }}>Cancel</button>;
  return (
    <tr className={k.active ? "" : "off"}>
      <td>{mode === "rename" ? (
        <form className="row" onSubmit={(e) => { e.preventDefault(); run(() => account.renameKey(k.id, label)); }}>
          <input aria-label="Key name" value={label} maxLength={60} required autoFocus onChange={(e) => setLabel(e.target.value)} />
          <button className="quiet" disabled={busy}>Save</button>{cancel}</form>
      ) : k.label}{err && <Problem text={err} />}</td>
      <td className="mono dim">{k.hint ? `…${k.hint}` : "–"}</td>
      <td className="nowrap">{when(k.created)}</td>
      <td className="nowrap">{k.last_used ? when(k.last_used) : "Never"}</td>
      <td className="n">{usd(k.charged_usd)}</td>
      <td className="actions">{!k.active ? <span className="dim">Revoked</span> : mode === "revoke" ? (
        <><span>Stop this key for good?</span><button className="danger" disabled={busy} onClick={() => run(() => account.revokeKey(k.id))}>Revoke</button>{cancel}</>
      ) : mode === "" && <><button className="quiet" onClick={() => setMode("rename")}>Rename</button><button className="quiet" onClick={() => setMode("revoke")}>Revoke</button></>}</td>
    </tr>
  );
}

export default function Keys() {
  const { data, error, reload } = useLoad(account.keys, []);
  const [label, setLabel] = useState(""), [old, setOld] = useState(""), [fresh, setFresh] = useState(""), [said, setSaid] = useState("");
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const submit = (f: () => Promise<void>) => async (e: FormEvent) => {
    e.preventDefault(); setBusy(true); setErr(""); setSaid("");
    try { await f(); reload(); } catch (e) { setErr(errText(e)); } finally { setBusy(false); }
  };
  return (
    <>
      <h1>API keys</h1>
      <p className="lede">Send a key as <code>Authorization: Bearer &lt;key&gt;</code> to <code>{location.origin}/v1</code>. All your keys spend the same credit; each has its own memory.</p>
      {fresh && <NewKey key={fresh} value={fresh} done={() => setFresh("")} />}
      <section className="panel">
        <form className="row" onSubmit={submit(async () => { const k = await account.createKey(label); setFresh(k.key); setLabel(""); })}>
          <label>Name<input value={label} maxLength={60} required placeholder="e.g. production agent" onChange={(e) => setLabel(e.target.value)} /></label>
          <button className="primary" disabled={busy}>Create key</button>
        </form>
        <details><summary>Add a key you already have</summary>
          <form className="row" onSubmit={submit(async () => { const r = await account.claimKey(old); setOld(""); setSaid(`Key added. ${usd(r.credit_moved_usd)} of credit moved to your account.`); })}>
            <label>Existing key<input type="password" autoComplete="off" value={old} required placeholder="lim_…" onChange={(e) => setOld(e.target.value)} /></label>
            <button className="quiet" disabled={busy}>Add key</button>
          </form>
          <p className="dim small">For a key the operator sent you. It keeps working, and its credit joins your account's balance.</p>
        </details>
        {err && <Problem text={err} />}{said && <p role="status">{said}</p>}
      </section>
      {error ? <Problem text={error} retry={reload} /> : !data ? <p className="dim">Loading…</p> : data.keys.length === 0 ? <p className="dim">No keys yet.</p> : (
        <section className="panel"><div className="scroll"><table>
          <thead><tr><th>Name</th><th>Ends in</th><th>Created</th><th>Last charged call</th><th className="n">Charged</th><th><span className="sr">Actions</span></th></tr></thead>
          <tbody>{data.keys.map((k) => <KeyRow key={k.id} k={k} changed={reload} />)}</tbody></table></div></section>
      )}
    </>
  );
}
