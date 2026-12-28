import { Fragment, useState, type FormEvent, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import { admin, type AdminAccount, type AdminKey, type OpenCreditRequest, type Settings } from "../../lib/api";
import NotFound from "../NotFound";
import AdminOverview from "./AdminOverview";
import { CountryEdit, CountrySelect } from "./Country";
import Quality from "./Quality";
import { errText, keyFile, Problem, Secret, usd, useAccount, useLoad, when } from "./shared";

const FROM = { key: "set for this key", server: "set for the server", environment: "from the server's environment", default: "built-in default" };
const SETTINGS: [string, string, string][] = [
  ["memory-cap", "Memory records per key", "The most records one key may hold. “off” removes the limit."],
  ["memory-billing", "Charge for memory calls", "When off, memory calls are free. Other calls are still charged."],
  ["memory-record-price", "Price per 1,000 facts recorded (USD)", ""],
  ["memory-current-price", "Price per 1,000 facts asked for (USD)", ""],
];

/** Run one change at a time and show its error. */
function useAction() {
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const run = async (f: () => Promise<unknown>) => {
    setBusy(true); setErr("");
    try { await f(); return true; } catch (e) { setErr(errText(e)); return false; } finally { setBusy(false); }
  };
  return { busy, err, setErr, run };
}

/** A setting's value as people read it. The server sends numbers as text. */
const shown = (name: string, v: string | number | boolean) =>
  name === "memory-billing" ? (v === true || v === "on" ? "On" : "Off") : Number.isNaN(Number(v)) ? "No limit" : name.endsWith("price") ? usd(Number(v)) : Number(v).toLocaleString();

function Setting({ name, title, help, now, forKey, changed }: {
  name: string; title: string; help: string; now: Settings[string]; forKey?: string; changed: (s: Settings) => void }) {
  const raw = typeof now.value === "boolean" ? (now.value ? "on" : "off") : String(now.value);
  const [value, setValue] = useState(raw), { busy, err, run } = useAction();
  const own = now.from === (forKey ? "key" : "server");
  const save = (v: string) => run(async () => changed((await admin.setSetting(name, v, forKey)).settings));
  return (
    <div className="setting">
      <div className="what"><p className="title">{title}</p><p className="now"><b>{shown(name, now.value)}</b> <span className="dim small">{FROM[now.from]}</span></p>{help && <p className="dim small">{help}</p>}</div>
      <form className="row" onSubmit={(e) => { e.preventDefault(); save(value); }}>
        {name === "memory-billing"
          ? <button type="button" role="switch" className="switch" aria-checked={raw === "on"} aria-label={title} disabled={busy} onClick={() => save(raw === "on" ? "off" : "on")}><i /></button>
          : <><input aria-label={`New value: ${title}`} value={value} required onChange={(e) => setValue(e.target.value)} />
            <button className="quiet" disabled={busy || value.trim() === raw}>Save</button></>}
        {own && <button type="button" className="quiet" disabled={busy}
          onClick={() => run(async () => changed((await admin.resetSetting(name, forKey)).settings))}>Reset</button>}
      </form>
      {err && <Problem text={err} />}
    </div>
  );
}

function SettingsPanel({ forKey, changed }: { forKey?: string; changed?: () => void }) {
  const { data, setData, error, reload } = useLoad(() => admin.settings(forKey), [forKey]);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  return <>{SETTINGS.map(([name, title, help]) => {
    const now = data.settings[name];
    return now && <Setting key={`${name}|${now.value}|${now.from}`} {...{ name, title, help, now, forKey }}
      changed={(settings) => { setData({ settings }); changed?.(); }} />;
  })}</>;
}

/** An amount of credit to add, inside a table row. */
function TopUp({ who, add, close, ask = "" }: { who: string; ask?: string; add: (n: number) => Promise<unknown>; close: (added: boolean) => void }) {
  const [amount, setAmount] = useState(ask), { busy, err, run } = useAction();
  const submit = async (e: FormEvent) => { e.preventDefault(); if (await run(() => add(Number(amount)))) close(true); };
  return (
    <form className="row" onSubmit={submit}>
      <label className="amount">Add credit (USD)<input type="number" min="0.01" max="100000" step="0.01" required autoFocus
        aria-label={`Credit to add to ${who}, in USD`} value={amount} onChange={(e) => setAmount(e.target.value)} /></label>
      <button className="primary" disabled={busy}>Add</button>
      <button type="button" className="quiet" onClick={() => close(false)}>Cancel</button>
      {err && <Problem text={err} />}
    </form>
  );
}

function Search({ label, find }: { label: string; find: (s: string) => void }) {
  const [text, setText] = useState("");
  return (
    <form className="row" role="search" onSubmit={(e) => { e.preventDefault(); find(text.trim()); }}>
      <label>{label}<input type="search" value={text} maxLength={200} onChange={(e) => { setText(e.target.value); if (!e.target.value) find(""); }} /></label>
      <button className="quiet">Search</button>
    </form>
  );
}

function Pages({ offset, next, go }: { offset: number; next: number | null; go: (n: number) => void }) {
  if (!offset && next === null) return null;
  return <div className="row"><button className="quiet" disabled={!offset} onClick={() => go(Math.max(0, offset - 50))}>Newer</button>
    <button className="quiet" disabled={next === null} onClick={() => next !== null && go(next)}>Older</button></div>;
}

function CreateForm({ field, action, busy, err, submit }: {
  field: ReactNode; action: string; busy: boolean; err: string; submit: (credit: number, country: string) => Promise<boolean> }) {
  const [credit, setCredit] = useState("0"), [country, setCountry] = useState("");
  return (
    <section className="panel">
      <form className="row" onSubmit={async (e) => { e.preventDefault(); if (await submit(Number(credit), country)) { setCredit("0"); setCountry(""); } }}>
        {field}
        <label className="amount">Credit (USD)<input type="number" min="0" max="100000" step="0.01" required value={credit} onChange={(e) => setCredit(e.target.value)} /></label>
        <label>Customer's country<CountrySelect value={country} set={setCountry} /></label>
        <button className="primary" disabled={busy}>{action}</button>
      </form>
      {err && <Problem text={err} />}
    </section>
  );
}

function KeyRow({ k, changed }: { k: AdminKey; changed: () => void }) {
  const [open, setOpen] = useState<"" | "credit" | "settings">(""), { busy, err, run } = useAction();
  const toggle = (what: "credit" | "settings") => setOpen(open === what ? "" : what);
  return (
    <>
      <tr className={k.active ? "" : "off"}>
        <td className="wrap">{k.label ?? k.name}{k.account ? <div className="dim small">{k.account}</div> : <div className="small"><CountryEdit who={k.name} account={false} country={k.country} changed={changed} /></div>}
          <div className="mono dim">{k.hint ? `…${k.hint}` : ""}</div>{err && <Problem text={err} />}</td>
        <td className="n">{usd(k.credit_usd)}{k.account && <div className="dim small">account's</div>}</td>
        <td className="n">{usd(k.charged_usd)}<div className="dim small">{k.requests.toLocaleString()} calls</div></td>
        <td className="n" title={k.records === null ? "Counted once the key is used again" : undefined}>{k.records?.toLocaleString() ?? "–"}</td>
        <td className="nowrap">{k.last_used ? when(k.last_used) : "Never"}</td>
        <td className="actions">
          <button className="quiet" aria-expanded={open === "credit"} onClick={() => toggle("credit")}>Top up</button>
          <button className="quiet" aria-expanded={open === "settings"} onClick={() => toggle("settings")}>Memory{k.own_settings > 0 && ` (${k.own_settings} set)`}</button>
          <button className="quiet" disabled={busy} onClick={async () => { if (await run(() => admin.setActive(k.name, !k.active))) changed(); }}>{k.active ? "Disable" : "Enable"}</button>
        </td>
      </tr>
      {open && <tr className="open"><td colSpan={6}>{open === "settings" ? <SettingsPanel forKey={k.name} changed={changed} /> : <>
        {k.account && <p className="dim small">This key spends its account's credit, so this adds to the balance of {k.account}.</p>}
        <TopUp who={k.label ?? k.name} add={(n) => admin.topUpKey(k.name, n)} close={(added) => { setOpen(""); if (added) changed(); }} /></>}</td></tr>}
    </>
  );
}

function KeysTab() {
  const [at, setAt] = useState({ search: "", offset: 0 });
  const { data, error, reload } = useLoad(() => admin.keys(at.search, at.offset), [at]);
  const [name, setName] = useState(""), [fresh, setFresh] = useState<{ name: string; key: string } | null>(null), action = useAction();
  return (
    <>
      {fresh && <Secret key={fresh.key} title={`Copy the key for ${fresh.name} now`} value={fresh.key} file={keyFile(fresh.name, fresh.key)} done={() => setFresh(null)}
        note="It is shown only this once. If it is lost, disable it and create another." />}
      <CreateForm action="Create key" busy={action.busy} err={action.err}
        field={<label>New key's name<input value={name} maxLength={100} required placeholder="e.g. a customer or pilot" onChange={(e) => setName(e.target.value)} /></label>}
        submit={(credit, country) => action.run(async () => { setFresh(await admin.createKey(name, credit, country)); setName(""); reload(); })} />
      <section className="panel">
        <div className="filters"><Search label="Find by key name or account email" find={(search) => setAt({ search, offset: 0 })} /></div>
        {error ? <Problem text={error} retry={reload} /> : !data ? <p className="dim">Loading…</p> : data.keys.length === 0 ? <p className="dim">{at.search ? "No key matches." : "No keys yet."}</p> : (
          <div className="scroll"><table>
            <thead><tr><th>Key</th><th className="n">Balance</th><th className="n">Charged</th><th className="n">Memory records</th><th>Last charged call</th><th><span className="sr">Actions</span></th></tr></thead>
            <tbody>{data.keys.map((k) => <KeyRow key={k.name} k={k} changed={reload} />)}</tbody></table></div>)}
        {data && <Pages offset={at.offset} next={data.next} go={(offset) => setAt({ ...at, offset })} />}
      </section>
    </>
  );
}

function AccountRow({ a, changed }: { a: AdminAccount; changed: () => void }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <tr>
        <td className="wrap">{a.email}{a.admin && <div className="small">Admin</div>}{a.temporary_password && <div className="dim small">Has not replaced the temporary password</div>}</td>
        <td><CountryEdit who={a.email} account country={a.country} changed={changed} /></td>
        <td className="n">{usd(a.credit_usd)}</td><td className="n">{a.active_keys}</td><td className="nowrap">{when(a.created)}</td>
        <td className="actions"><button className="quiet" aria-expanded={open} onClick={() => setOpen(!open)}>Top up</button></td>
      </tr>
      {open && <tr className="open"><td colSpan={6}><TopUp who={a.email} add={(n) => admin.topUpAccount(a.email, n)} close={(added) => { setOpen(false); if (added) changed(); }} /></td></tr>}
    </>
  );
}

function AccountsTab() {
  const [at, setAt] = useState({ search: "", offset: 0 });
  const { data, error, reload } = useLoad(() => admin.accounts(at.search, at.offset), [at]);
  const [email, setEmail] = useState(""), [fresh, setFresh] = useState<{ email: string; password: string } | null>(null), action = useAction();
  return (
    <>
      {fresh && <Secret key={fresh.password} title={`Temporary password for ${fresh.email}`} value={fresh.password} done={() => setFresh(null)}
        note="Send it to them yourself. It is shown only this once, and they must replace it when they first sign in." />}
      <CreateForm action="Create account" busy={action.busy} err={action.err}
        field={<label>New account's email<input type="email" value={email} maxLength={254} required onChange={(e) => setEmail(e.target.value)} /></label>}
        submit={(credit, country) => action.run(async () => { setFresh(await admin.createAccount(email, credit, country)); setEmail(""); reload(); })} />
      <section className="panel">
        <div className="filters"><Search label="Find by email" find={(search) => setAt({ search, offset: 0 })} /></div>
        {error ? <Problem text={error} retry={reload} /> : !data ? <p className="dim">Loading…</p> : data.accounts.length === 0 ? <p className="dim">No account matches.</p> : (
          <div className="scroll"><table>
            <thead><tr><th>Account</th><th>Country</th><th className="n">Balance</th><th className="n">Active keys</th><th>Created</th><th><span className="sr">Actions</span></th></tr></thead>
            <tbody>{data.accounts.map((a) => <AccountRow key={a.email} a={a} changed={reload} />)}</tbody></table></div>)}
        {data && <Pages offset={at.offset} next={data.next} go={(offset) => setAt({ ...at, offset })} />}
      </section>
    </>
  );
}

function ChangesTab() {
  const [before, setBefore] = useState<number | null>(null);
  const { data, error, reload } = useLoad(() => admin.changes(before), [before]);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  return (
    <section className="panel">
      {data.changes.length === 0 ? <p className="dim">No changes yet.</p> : <div className="scroll"><table>
        <thead><tr><th>When</th><th>Who</th><th>What</th><th>On</th><th>Before</th><th>After</th></tr></thead>
        <tbody>{data.changes.map((c) => <tr key={c.id}><td className="nowrap">{when(c.ts)}</td><td className="wrap">{c.who}</td><td>{c.action}</td>
          <td className="wrap">{c.target}</td><td>{c.old ?? "–"}</td><td>{c.new ?? "–"}</td></tr>)}</tbody></table></div>}
      {(before !== null || data.next !== null) && <div className="row"><button className="quiet" disabled={before === null} onClick={() => setBefore(null)}>Newest</button>
        <button className="quiet" disabled={data.next === null} onClick={() => setBefore(data.next)}>Older</button></div>}
    </section>
  );
}

function RequestRow({ r, changed }: { r: OpenCreditRequest; changed: () => void }) {
  const [open, setOpen] = useState(false), { busy, err, run } = useAction();
  return (
    <>
      <tr>
        <td className="wrap">{r.email}{err && <Problem text={err} />}</td><td className="n">{usd(r.amount_usd)}</td>
        <td className="wrap">{r.note || <span className="dim">–</span>}</td><td className="n">{usd(r.credit_usd)}</td><td className="nowrap">{when(r.ts)}</td>
        <td className="actions"><button className="quiet" aria-expanded={open} onClick={() => setOpen(!open)}>Top up</button>
          <button className="quiet" disabled={busy} onClick={async () => { if (await run(() => admin.dismissCreditRequest(r.email))) changed(); }}>Dismiss</button></td>
      </tr>
      {open && <tr className="open"><td colSpan={6}><TopUp who={r.email} ask={String(r.amount_usd)} add={(n) => admin.topUpAccount(r.email, n)}
        close={(added) => { setOpen(false); if (added) changed(); }} /></td></tr>}
    </>
  );
}

/** Accounts waiting for credit, above every tab. Nothing is shown when nobody is waiting. */
function CreditRequests({ changed }: { changed: () => void }) {
  const { data, error, reload } = useLoad(admin.creditRequests, []);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data?.total) return null;
  return (
    <section className="panel waiting">
      <h2>Credit requests ({data.total})</h2>
      <p className="dim small">Agree the payment with them first. Adding credit closes the request.</p>
      <div className="scroll"><table>
        <thead><tr><th>Account</th><th className="n">Asked for</th><th>Message</th><th className="n">Balance</th><th>Asked</th><th><span className="sr">Actions</span></th></tr></thead>
        <tbody>{data.requests.map((r) => <RequestRow key={`${r.email}|${r.ts}`} r={r} changed={() => { reload(); changed(); }} />)}</tbody></table></div>
      {data.total > data.requests.length && <p className="dim small">Showing the {data.requests.length} that have waited longest.</p>}
    </section>
  );
}

const TABS = { overview: "Overview", quality: "Quality", keys: "Keys", accounts: "Accounts", settings: "Memory settings", changes: "Change log" };
type Tab = keyof typeof TABS;

export default function Admin() {
  const [params, setParams] = useSearchParams();          // the tab is in the address, so a refresh stays on it
  const [turn, setTurn] = useState(0);                    // a new value loads the open tab again
  if (!useAccount().admin) return <NotFound />;
  const asked = params.get("tab") as Tab, tab: Tab = Object.hasOwn(TABS, asked ?? "") ? asked : "overview";
  const go = (t: Tab) => setParams(t === "overview" ? {} : { tab: t });
  return (
    <>
      <div className="filters adminhead"><h1>Admin</h1><div className="tabs">{(Object.keys(TABS) as Tab[]).map((t) =>
        <button key={t} aria-pressed={tab === t} onClick={() => go(t)}>{TABS[t]}</button>)}</div></div>
      <CreditRequests changed={() => setTurn((t) => t + 1)} />
      <Fragment key={turn}>{tab === "overview" ? <AdminOverview go={go} topUp={(c, close) =>
          <TopUp who={c.name} add={(n) => (c.account ? admin.topUpAccount(c.name, n) : admin.topUpKey(c.name, n))} close={close} />} />
        : tab === "quality" ? <Quality /> : tab === "settings" ? <><p className="lede">These apply to every key on the server. To give one key its own values, use its Memory button under Keys.</p>
          <div className="settings"><SettingsPanel /></div></>
        : tab === "keys" ? <KeysTab /> : tab === "accounts" ? <AccountsTab /> : <ChangesTab />}</Fragment>
    </>
  );
}
