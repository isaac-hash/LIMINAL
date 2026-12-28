import { useCallback, useEffect, useState } from "react";
import { Link, Navigate, NavLink, Outlet, useLocation } from "react-router-dom";
import { account, ApiError } from "../../lib/api";
import { errText, Problem, type AccountContext } from "./shared";
import "./account.css";

/** The frame around every signed-in page, and the guard in front of them. */
export default function AccountLayout() {
  const { pathname } = useLocation();
  const [email, setEmail] = useState<string | null | undefined>(undefined); // undefined = not known yet
  const [leaving, setLeaving] = useState(false), [err, setErr] = useState("");
  const check = useCallback(() => {
    setErr("");
    account.session().then((s) => setEmail(s.email), (e) => { if (e instanceof ApiError && e.status === 404) setEmail(null); else setErr(errText(e)); });
  }, []);
  useEffect(check, [check]);
  const signedOut = useCallback(() => setEmail(null), []);
  const signOut = async () => {
    setErr("");
    try { await account.logout(); setLeaving(true); setEmail(null); } catch (e) { setErr(errText(e)); }
  };
  if (email === null) return <Navigate to="/login" replace state={leaving ? null : { from: pathname }} />;
  if (email === undefined) return <main className="acct">{err ? <Problem text={err} retry={check} /> : <p className="dim">Loading…</p>}</main>;
  return (
    <div className="acct">
      <header className="top">
        <Link to="/" className="brand">LIMINAL</Link>
        <nav aria-label="Account">
          <NavLink to="/dashboard">Dashboard</NavLink><NavLink to="/history">History</NavLink><NavLink to="/keys">API keys</NavLink>
        </nav>
        <span className="who">{email}</span>
        <button className="quiet" onClick={signOut}>Sign out</button>
      </header>
      {err && <Problem text={err} />}
      <main><Outlet context={{ email, signedOut } satisfies AccountContext} /></main>
    </div>
  );
}
