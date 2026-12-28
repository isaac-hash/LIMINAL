import { Link } from "react-router-dom";
import { account, type Day } from "../../lib/api";
import { Problem, usd, useLoad } from "./shared";

const dayName = (d: string) => new Date(d + "T00:00:00Z").toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });

/** A round axis maximum (1, 2, 5 x 10^n) at or above n; even, so the middle gridline is a whole number. */
function niceMax(n: number) {
  const p = 10 ** Math.floor(Math.log10(Math.max(n, 1)));
  return Math.max(2, [1, 2, 4, 6, 8, 10].map((m) => m * p).find((v) => v >= n)!);
}

function DailyChart({ days }: { days: Day[] }) {
  const top = niceMax(Math.max(...days.map((d) => d.requests)));
  const total = days.reduce((n, d) => n + d.requests, 0);
  return (
    <>
      <div className="chart" role="group" aria-label={`Requests per day, last ${days.length} days: ${total} in total`}>
        {[top, top / 2, 0].map((v) => <div key={v} className="grid" style={{ bottom: `${(v / top) * 100}%` }}><span>{v.toLocaleString()}</span></div>)}
        <div className="bars">{days.map((d, i) => (
          <div key={d.date} className="day" tabIndex={0} aria-label={`${dayName(d.date)}: ${d.requests} requests, ${usd(d.charged_usd)}`}>
            {d.requests > 0 && <i style={{ height: `${(d.requests / top) * 100}%` }} />}
            <div className={`tip ${i < 5 ? "start" : i > days.length - 6 ? "end" : ""}`} aria-hidden="true">
              <strong>{d.requests.toLocaleString()} request{d.requests === 1 ? "" : "s"}</strong><span>{usd(d.charged_usd)}</span><span>{dayName(d.date)}</span></div>
          </div>))}
        </div>
      </div>
      <div className="xaxis"><span>{dayName(days[0].date)}</span><span>{dayName(days[Math.floor(days.length / 2)].date)}</span><span>{dayName(days[days.length - 1].date)}</span></div>
      <details><summary>Show as a table</summary>
        <table><thead><tr><th>Day (UTC)</th><th className="n">Requests</th><th className="n">Charged</th></tr></thead>
          <tbody>{days.filter((d) => d.requests).reverse().map((d) => <tr key={d.date}><td>{dayName(d.date)}</td><td className="n">{d.requests.toLocaleString()}</td><td className="n">{usd(d.charged_usd)}</td></tr>)}</tbody></table>
      </details>
    </>
  );
}

export default function Dashboard() {
  const { data, error, reload } = useLoad(account.usage, []);
  if (error) return <Problem text={error} retry={reload} />;
  if (!data) return <p className="dim">Loading…</p>;
  const models = Object.entries(data.by_model ?? {}).sort((a, b) => b[1].charged_usd - a[1].charged_usd);
  const days = data.daily ?? [], credit = data.credit_remaining_usd ?? 0;
  const month = days.reduce((s, d) => ({ requests: s.requests + d.requests, usd: s.usd + d.charged_usd }), { requests: 0, usd: 0 });
  return (
    <>
      <h1>Dashboard</h1>
      <section className="tiles">
        <div><span>Credit remaining</span><strong>{usd(credit)}</strong><small>Shared by all your keys</small></div>
        <div><span>Spent, last 30 days</span><strong>{usd(month.usd)}</strong></div>
        <div><span>Requests, last 30 days</span><strong>{month.requests.toLocaleString()}</strong></div>
      </section>
      {credit <= 0 && <p className="notice">You have no credit, so model calls are refused with error 402. Ask the operator of this server to top up your account.</p>}
      {models.length === 0 ? (
        <section className="panel empty"><h2>No requests yet</h2><p className="dim">Usage appears here after your first call. <Link to="/keys">Create an API key</Link> to start.</p></section>
      ) : (
        <>
          <section className="panel"><h2>Requests per day</h2><DailyChart days={days} /></section>
          <section className="panel"><h2>Usage by model, all time</h2>
            <div className="scroll"><table><thead><tr><th>Model</th><th className="n">Requests</th><th className="n">Documents</th><th className="n">Charged</th></tr></thead>
              <tbody>{models.map(([m, u]) => <tr key={m}><td className="mono">{m}</td><td className="n">{u.requests.toLocaleString()}</td><td className="n">{u.documents.toLocaleString()}</td><td className="n">{usd(u.charged_usd)}</td></tr>)}</tbody></table></div>
          </section>
        </>
      )}
      <p className="dim small">Calls that cost nothing are not counted here.</p>
    </>
  );
}
