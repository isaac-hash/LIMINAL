import { useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import type { Day, Usage } from "../../lib/api";
import { dayName, usd } from "./shared";
import Skyline from "./Skyline";
import "./dashboard.css";

export const count = (n: number, one: string) => `${n.toLocaleString()} ${one}${n === 1 ? "" : "s"}`;
export const sum = (days: Day[], of: "requests" | "charged_usd") => days.reduce((n, d) => n + d[of], 0);

/** A round axis maximum at or above n. */
function niceMax(n: number) {
  if (n <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(n));
  return [1, 2, 3, 4, 5, 6, 8, 10].map((m) => m * p).find((v) => v >= n * 0.999999)!;
}

/** Dollars per day, with a crosshair and a table. */
export function SpendChart({ days }: { days: Day[] }) {
  const [at, setAt] = useState<number | null>(null);
  const top = niceMax(Math.max(...days.map((d) => d.charged_usd))), last = days.length - 1;
  const x = (i: number) => (i / last) * 100, y = (d: Day) => 100 - (d.charged_usd / top) * 100;
  const line = days.map((d, i) => `${x(i)},${y(d)}`).join(" ");
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setAt(Math.min(last, Math.max(0, Math.round(((e.clientX - r.left) / r.width) * last))));
  };
  const key = (e: KeyboardEvent) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (step) { e.preventDefault(); setAt((i) => Math.min(last, Math.max(0, (i ?? last) + step))); }
  };
  const d = at === null ? null : days[at];
  return (
    <>
      <div className="spend">
        {[top, top / 2, 0].map((v) => <div key={v} className="rule" style={{ bottom: `${(v / top) * 100}%` }}><span>{usd(v)}</span></div>)}
        <div className="plotarea" role="slider" tabIndex={0} aria-label="Spend per day. Use the left and right arrow keys to read each day."
          aria-valuemin={0} aria-valuemax={last} aria-valuenow={at ?? last} aria-valuetext={`${dayName(days[at ?? last].date)}: ${usd(days[at ?? last].charged_usd)}`}
          onPointerMove={move} onPointerDown={move} onPointerLeave={() => setAt(null)} onKeyDown={key} onFocus={() => setAt((i) => i ?? last)} onBlur={() => setAt(null)}>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <defs><linearGradient id="spend-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#8B6CFF" stopOpacity=".38" /><stop offset="1" stopColor="#8B6CFF" stopOpacity="0" /></linearGradient></defs>
            <polygon points={`0,100 ${line} 100,100`} fill="url(#spend-fill)" />
            <polyline points={line} fill="none" stroke="#8B6CFF" strokeWidth="2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          </svg>
          {d && <>
            <div className="cross" style={{ left: `${x(at!)}%` }} /><i className="dot" style={{ left: `${x(at!)}%`, top: `${y(d)}%` }} />
            <div className={`tip ${at! < days.length / 4 ? "start" : at! > (days.length * 3) / 4 ? "end" : ""}`} style={{ left: `${x(at!)}%` }} aria-hidden="true">
              <strong>{usd(d.charged_usd)}</strong><span>{count(d.requests, "request")}</span><span>{dayName(d.date)}</span></div></>}
        </div>
      </div>
      <div className="xaxis"><span>{dayName(days[0].date)}</span><span>{dayName(days[Math.floor(days.length / 2)].date)}</span><span>{dayName(days[last].date)}</span></div>
      <details><summary>Show as a table</summary>
        <div className="scroll"><table><thead><tr><th>Day (UTC)</th><th className="n">Requests</th><th className="n">Charged</th></tr></thead>
          <tbody>{days.filter((d) => d.requests).reverse().map((d) => <tr key={d.date}><td>{dayName(d.date)}</td><td className="n">{d.requests.toLocaleString()}</td><td className="n">{usd(d.charged_usd)}</td></tr>)}</tbody></table></div>
      </details>
    </>
  );
}

export function Models({ title, usage }: { title: string; usage: NonNullable<Usage["by_model"]> }) {
  const models = Object.entries(usage).sort((a, b) => b[1].requests - a[1].requests);
  const max = Math.max(1, ...models.map(([, u]) => u.requests));
  return (
    <section className="card models">
      <h2>{title}</h2>
      <ul>{models.map(([m, u]) => (
        <li key={m}>
          <div><span className="mono">{m.replace(/^liminal\//, "")}</span><b>{u.requests.toLocaleString()}</b></div>
          <div className="meter" aria-hidden="true"><i style={{ width: `${(u.requests / max) * 100}%` }} /></div>
          <small>{usd(u.charged_usd)}{u.documents > 0 && ` · ${count(u.documents, "document")}`}</small>
        </li>))}</ul>
    </section>
  );
}

/** Requests per day as a city, next to the total and the day picked. `empty` is said when there is nothing to draw. */
export function City({ days, empty }: { days: Day[]; empty?: ReactNode }) {
  const [picked, setPicked] = useState<Day | null>(null);
  const total = sum(days, "requests"), busiest = days.reduce((a, b) => (b.requests > a.requests ? b : a), days[0]);
  const shown = picked ?? (total ? busiest : null);
  return (
    <section className="card city">
      <div className="says">
        <h2>Requests, last 30 days</h2>
        <strong className="big">{total.toLocaleString()}</strong>
        {empty ? <p>{empty}</p>
          : shown ? <p className="read"><span>{picked ? "Selected day" : "Busiest day"}</span><b>{dayName(shown.date)}</b>{count(shown.requests, "request")}, {usd(shown.charged_usd)}</p>
          : <p>No requests in this period.</p>}
      </div>
      <Skyline days={days} active={shown} onPick={setPicked} />
    </section>
  );
}
