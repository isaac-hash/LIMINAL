import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { account, type Day } from "../../lib/api";
import { City, count, Models, SpendChart, sum } from "./panels";
import { errText, Problem, usd, useAccount, useLoad, when } from "./shared";

/** There is no online payment yet: the account asks for credit and an admin adds it. */
function RequestCredit() {
  const { email } = useAccount(), { data, setData, error, reload } = useLoad(account.creditRequest, []);
  const [open, setOpen] = useState(false), [amount, setAmount] = useState("10"), [note, setNote] = useState("");
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return null;
  const asked = data.request;
  const show = () => { if (asked) { setAmount(String(asked.amount_usd)); setNote(asked.note); } setErr(""); setOpen(true); };
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setBusy(true); setErr("");
    try { setData(await account.askForCredit(Number(amount), note)); setOpen(false); } catch (x) { setErr(errText(x)); } finally { setBusy(false); }
  };
  if (!open) return (
    <div className="ask" role="status">
      {asked && <p>You asked for <b>{usd(asked.amount_usd)}</b> on {when(asked.ts)}. We will contact you at <b>{email}</b>.</p>}
      <button className="go" onClick={show}>{asked ? "Change request" : "Request credit"}</button>
    </div>);
  return (
    <form className="ask" onSubmit={submit}>
      <label>Amount (USD)<input type="number" min="1" max="10000" step="0.01" required autoFocus value={amount} onChange={(e) => setAmount(e.target.value)} /></label>
      <label>Message (optional)<textarea rows={2} maxLength={500} placeholder="What you are building, or another way to reach you" value={note} onChange={(e) => setNote(e.target.value)} /></label>
      <p className="small">Nothing is charged now. We will contact you at <b>{email}</b> to arrange payment.</p>
      {err && <Problem text={err} />}
      <div className="row"><button className="go" disabled={busy}>Send request</button><button type="button" className="link" onClick={() => setOpen(false)}>Cancel</button></div>
    </form>);
}

function Credit({ credit, week }: { credit: number; week: Day[] }) {
  const perDay = sum(week, "charged_usd") / 7, left = perDay > 0 ? Math.floor(credit / perDay) : null;
  return (
    <section className="card credit">
      <h2>Credit remaining</h2>
      <strong className="big">{usd(credit)}</strong>
      <p>{credit <= 0 ? <>Calls that cost money are refused with error 402 until credit is added.</>
        : left === null ? "Shared by all your keys."
        : <>Lasts <b>{left > 365 ? "more than a year" : left < 1 ? "less than a day" : `about ${count(left, "day")}`}</b> at the pace of the last 7 days.</>}</p>
      <RequestCredit />
      <Link to="/keys">Manage API keys</Link>
    </section>
  );
}

function Week({ now, before }: { now: number; before: number }) {
  const change = before ? Math.round(((now - before) / before) * 100) : null;
  return (
    <section className="card week">
      <h2>Last 7 days</h2>
      <p>{now === 0 ? "No requests in the last 7 days." : <>Your keys made <b>{count(now, "request")}</b>{change === null ? "."
        : change === 0 ? ", the same as the 7 days before." : <>, <b>{Math.abs(change)}%</b> {change > 0 ? "more" : "fewer"} than the 7 days before.</>}</>}</p>
    </section>
  );
}

function Recent() {
  const { data, error, reload } = useLoad(() => account.requests("", null), []);
  return (
    <section className="card recent">
      <h2>Latest requests <Link to="/history">See all</Link></h2>
      {error ? <Problem text={error} retry={reload} /> : !data ? <p className="dim">Loading…</p> : (
        <div className="scroll"><table><thead><tr><th>Time</th><th>Model</th><th>Key</th><th className="n">Charged</th></tr></thead>
          <tbody>{data.requests.slice(0, 6).map((r) => <tr key={r.id}><td className="nowrap">{when(r.ts)}</td><td className="mono">{r.model}</td><td>{r.key}</td><td className="n">{usd(r.charged_usd)}</td></tr>)}</tbody></table></div>)}
    </section>
  );
}

export default function Dashboard() {
  const { data, error, reload } = useLoad(account.usage, []);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  const used = Object.keys(data.by_model ?? {}).length > 0;
  const days = data.daily ?? [], week = days.slice(-7);
  return (
    <div className="dash">
      <h1>Dashboard</h1>
      <div className="bento">
        <City days={days} empty={used ? undefined
          : <>Each tower will be one day of requests. <Link to="/keys">Create an API key</Link> and make your first call to start building.</>} />
        <Credit credit={data.credit_remaining_usd ?? 0} week={week} />
        <Week now={sum(week, "requests")} before={sum(days.slice(-14, -7), "requests")} />
        {used && <>
          <section className="card spending"><h2>Spent, last 30 days</h2><strong className="big">{usd(sum(days, "charged_usd"))}</strong><SpendChart days={days} /></section>
          <Models title="Models, all time" usage={data.by_model!} />
          <Recent />
        </>}
      </div>
      <p className="dim small">Days are in UTC. Calls that cost nothing are not counted here.</p>
    </div>
  );
}
