import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link, Navigate, NavLink, Outlet, useLocation } from "react-router-dom";
import { account, ApiError, type Session } from "../../lib/api";
import { errText, Problem, type AccountContext } from "./shared";
import "./account.css";

/** Shown in place of every page until a temporary password is replaced. */
function ChoosePassword({ email, done, signOut }: { email: string; done: () => void; signOut: () => void }) {
  const [password, setPassword] = useState(""), [again, setAgain] = useState("");
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (password !== again) return setErr("The two passwords are not the same.");
    setBusy(true); setErr("");
    try { await account.choosePassword(password); done(); } catch (e) { setErr(errText(e)); setBusy(false); }
  };
  return (
    <main className="acct auth">
      <Link to="/" className="brand">LIMINAL</Link>
      <h1>Choose your password</h1>
      <p className="dim">You signed in with a temporary password. Replace it to continue.</p>
      <form onSubmit={submit}>
        <input type="email" name="email" autoComplete="username" value={email} readOnly hidden />
        <label>New password<input type="password" autoComplete="new-password" required minLength={10} maxLength={200} autoFocus
          aria-describedby="pw-hint" value={password} onChange={(e) => setPassword(e.target.value)} /></label>
        <p id="pw-hint" className="dim small">At least 10 characters.</p>
        <label>New password again<input type="password" autoComplete="new-password" required maxLength={200}
          value={again} onChange={(e) => setAgain(e.target.value)} /></label>
        {err && <Problem text={err} />}
        <button className="primary" disabled={busy}>{busy ? "One moment…" : "Save password"}</button>
      </form>
      <button className="link" onClick={signOut}>Sign out</button>
    </main>
  );
}

/** The frame around every signed-in page, and the guard in front of them. */
export default function AccountLayout() {
  const { pathname } = useLocation();
  const [session, setSession] = useState<Session | null | undefined>(undefined); // undefined = not known yet
  const [leaving, setLeaving] = useState(false), [err, setErr] = useState("");
  const check = useCallback(() => {
    setErr("");
    account.session().then((s) => setSession(s.email ? s : null), (e) => { if (e instanceof ApiError && e.status === 404) setSession(null); else setErr(errText(e)); });
  }, []);
  useEffect(check, [check]);
  const signedOut = useCallback(() => setSession(null), []);
  const signOut = async () => {
    setErr("");
    try { await account.logout(); setLeaving(true); setSession(null); } catch (e) { setErr(errText(e)); }
  };
  if (session === null) return <Navigate to="/login" replace state={leaving ? null : { from: pathname }} />;
  if (session === undefined) return <main className="acct">{err ? <Problem text={err} retry={check} /> : <p className="dim">Loading…</p>}</main>;
  const email = session.email!, admin = session.admin;
  if (session.must_change_password) return <ChoosePassword email={email} done={check} signOut={signOut} />;
  return (
    <div className="acct">
      <header className="top">
        <Link to="/" className="brand">LIMINAL</Link>
        <nav aria-label="Account">
          <NavLink to="/dashboard">Dashboard</NavLink><NavLink to="/history">History</NavLink><NavLink to="/keys">API keys</NavLink>
          {admin && <NavLink to="/admin">Admin</NavLink>}
        </nav>
        <span className="who">{email}</span>
        <button className="quiet" onClick={signOut}>Sign out</button>
      </header>
      {err && <Problem text={err} />}
      <main><Outlet context={{ email, admin, signedOut } satisfies AccountContext} /></main>
    </div>
  );
}
