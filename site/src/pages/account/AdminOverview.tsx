import { lazy, Suspense, useState, type ReactNode } from "react";
import { admin, type Customer, type Overview, type PlaceBy } from "../../lib/api";
import { countryName } from "../../lib/countries";
import { CountryEdit } from "./Country";
import { City, count, Models, SpendChart, sum } from "./panels";
import { Problem, usd, useLoad } from "./shared";

const Globe = lazy(() => import("./Globe"));      // the map is only loaded on this page
type Tab = "keys" | "accounts";
const UNKNOWN = "unknown";                         // the filter for calls whose country is not known

function Countries({ o, by, picked, pick, setBy }: { o: Overview; by: PlaceBy; picked: string | null; pick: (code: string) => void; setBy: (by: PlaceBy) => void }) {
  const places = o.countries[by], known = places.filter((p) => p.country), top = Math.max(1, ...places.map((p) => p.requests));
  return (
    <section className="card countries">
      <div className="filters"><h2>Requests by country, last 30 days</h2>
        <div className="tabs" role="group" aria-label="Which country">
          <button aria-pressed={by === "customer"} onClick={() => setBy("customer")}>Customer's country</button>
          <button aria-pressed={by === "request"} onClick={() => setBy("request")}>Where calls came from</button></div></div>
      <div className="where">
        <Suspense fallback={<div className="globe"><p className="dim">Loading the map…</p></div>}><Globe places={places} picked={picked} pick={pick} /></Suspense>
        <div className="places">
          {places.length > 0 && <ul>{places.map((p) => { const code = p.country ?? UNKNOWN; return (
            <li key={code}><button aria-pressed={picked === code} onClick={() => pick(code)}>
              <span><b>{p.country ? countryName(p.country) : "Not known"}</b><b>{p.requests.toLocaleString()}</b></span>
              <i><i style={{ width: `${(p.requests / top) * 100}%` }} /></i>
              <span className="dim small"><span>{count(p.customers, "customer")}</span><span>{usd(p.charged_usd)}</span></span></button></li>); })}</ul>}
          {known.length === 0 && <p className="dim small">{by === "customer" ? "No country is set for these customers yet. Set it in the table below or under Accounts; new sign-ups choose one."
            : o.locates_requests ? "Calls are located from now on. Older calls, and calls from this computer or a private network, have no country."
            : "This server cannot locate calls yet. See “Countries” in liminal_api/README.md."}</p>}
          <p className="dim small">{by === "request" ? <>Calls often come from a customer's cloud server, not from where the customer is. Only the country is stored, never the address. <a href="https://db-ip.com" target="_blank" rel="noreferrer">IP Geolocation by DB-IP</a></>
            : "The country chosen at sign-up or set by an admin."}</p>
        </div>
      </div>
    </section>
  );
}

function lasts(c: Customer) {
  if (c.credit_usd <= 0) return "Nothing left";
  if (c.charged_7d_usd <= 0) return "–";
  const days = Math.floor(c.credit_usd / (c.charged_7d_usd / 7));
  return days > 365 ? "Over a year" : days < 1 ? "Less than a day" : `About ${count(days, "day")}`;
}

function CustomerRow({ c, topUp, changed }: { c: Customer; topUp: (close: () => void) => ReactNode; changed: () => void }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <tr>
        <td className="wrap">{c.name}{c.low && <span className="badge check low">Low credit</span>}<div className="dim small">{c.account ? "Account" : "Key without an account"}</div></td>
        <td><CountryEdit who={c.name} account={c.account} country={c.country} changed={changed} /></td>
        <td className="n">{c.requests.toLocaleString()}</td><td className="n">{usd(c.charged_usd)}</td><td className="n">{usd(c.credit_usd)}</td>
        <td className="nowrap">{lasts(c)}</td>
        <td className="actions"><button className="quiet" aria-expanded={open} onClick={() => setOpen(!open)}>Top up</button></td>
      </tr>
      {open && <tr className="open"><td colSpan={7}>{topUp(() => setOpen(false))}</td></tr>}
    </>
  );
}

/** The whole server at a glance. `topUp` draws the form that adds credit to a customer. */
export default function AdminOverview({ go, topUp }: { go: (tab: Tab) => void; topUp: (c: Customer, close: (added: boolean) => void) => ReactNode }) {
  const [by, setBy] = useState<PlaceBy>("customer"), [picked, setPicked] = useState<string | null>(null);
  const { data: o, error, reload } = useLoad(() => admin.overview(picked ?? undefined, by), []);
  if (error) return <Problem text={error} retry={reload} />;
  if (!o) return <p className="dim">Loading…</p>;
  if (!o.countries) return <Problem text="The server is still running an older version. Restart it to see this page." retry={reload} />;
  const show = (code: string | null, how = by) => { setPicked(code); setBy(how); reload(); };      // keeps the page while it loads
  const where = picked && (picked === UNKNOWN ? "no known country" : countryName(picked));
  const charged = sum(o.daily, "charged_usd"), kept = charged - o.upstream_cost_usd;
  const now = sum(o.daily.slice(-7), "requests"), before = sum(o.daily.slice(-14, -7), "requests");
  const change = before ? Math.round(((now - before) / before) * 100) : null, low = o.customers.filter((c) => c.low).length;
  return (
    <div className="dash">
      {where && <div className="showing" role="status"><span>{by === "customer" ? "Only customers in" : "Only calls from"} <b>{where}</b></span><button className="quiet" onClick={() => show(null)}>Show all countries</button></div>}
      <div className="bento">
        <City days={o.daily} empty={o.customers_total ? undefined : where ? "No charged requests here in this period." : "No charged requests in this period. Each tower will be one day of requests, from every customer."} />
        <section className="card credit">
          <h2>Charged, last 30 days</h2>
          <strong className="big">{usd(charged)}</strong>
          <p>Upstream models cost you <b>{usd(o.upstream_cost_usd)}</b> of that, which leaves <b>{kept < 0 ? "-" : ""}{usd(Math.abs(kept))}</b>.</p>
        </section>
        <section className="card week">
          <h2>Last 7 days</h2>
          <p>{now === 0 ? "No requests in the last 7 days." : <><b>{count(o.customers_7d, "customer")}</b> made <b>{count(now, "request")}</b>{change === null ? "."
            : change === 0 ? ", the same as the 7 days before." : <>, <b>{Math.abs(change)}%</b> {change > 0 ? "more" : "fewer"} than the 7 days before.</>}</>}</p>
        </section>
        <Countries o={o} by={by} picked={picked} pick={(code) => show(code === picked ? null : code)} setBy={(how) => show(null, how)} />
        {!where && <>
        <section className="card figure"><h2>Unspent customer credit</h2><strong className="big">{usd(o.credit_held_usd)}</strong></section>
        <section className="card figure"><h2>Accounts <button className="link" onClick={() => go("accounts")}>See all</button></h2><strong className="big">{o.accounts.toLocaleString()}</strong></section>
        <section className="card figure"><h2>Active keys <button className="link" onClick={() => go("keys")}>See all</button></h2><strong className="big">{o.active_keys.toLocaleString()}</strong></section></>}
        {o.customers_total > 0 && <>
          <section className="card recent"><h2>Customers, last 30 days</h2>
            <div className="scroll"><table><thead><tr><th>Customer</th><th>Country</th><th className="n">Requests</th><th className="n">Charged</th><th className="n">Credit left</th><th>Lasts</th><th><span className="sr">Actions</span></th></tr></thead>
              <tbody>{o.customers.map((c) => <CustomerRow key={`${c.account}|${c.name}`} c={c} changed={reload} topUp={(close) => topUp(c, (added) => { close(); if (added) reload(); })} />)}</tbody></table></div>
            <p className="dim small">{low > 0 && "Low credit: nothing left, or less than the last 7 days cost. "}{o.customers_total > o.customers.length && `Showing ${o.customers.length} of ${o.customers_total}, low credit first, then the highest charges.`}</p>
          </section>
          <section className="card spending"><h2>Charged per day</h2><SpendChart days={o.daily} /></section>
          <Models title="Models, last 30 days" usage={o.by_model} />
        </>}
      </div>
      <p className="dim small">Days are in UTC. Calls that cost nothing are not counted here.</p>
    </div>
  );
}
