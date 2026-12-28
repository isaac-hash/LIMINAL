import { Link } from "react-router-dom";
import { account, type Day } from "../../lib/api";
import { City, count, Models, SpendChart, sum } from "./panels";
import { Problem, usd, useLoad, when } from "./shared";

function Credit({ credit, week }: { credit: number; week: Day[] }) {
  const perDay = sum(week, "charged_usd") / 7, left = perDay > 0 ? Math.floor(credit / perDay) : null;
  return (
    <section className="card credit">
      <h2>Credit remaining</h2>
      <strong className="big">{usd(credit)}</strong>
      <p>{credit <= 0 ? <>Calls that cost money are refused with error 402. <b>Ask the operator of this server to top up your account.</b></>
        : left === null ? "Shared by all your keys."
        : <>Lasts <b>{left > 365 ? "more than a year" : left < 1 ? "less than a day" : `about ${count(left, "day")}`}</b> at the pace of the last 7 days.</>}</p>
      <Link className="go" to="/keys">Manage API keys</Link>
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
