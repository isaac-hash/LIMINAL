import { useEffect, useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { account, ApiError, type Session } from "../../lib/api";
import { errText } from "./shared";
import "./account.css";

const OFF: Session = { accounts: false, signup: false, email: null, admin: false, must_change_password: false };

export default function Login({ mode }: { mode: "login" | "signup" }) {
  const nav = useNavigate(), state = useLocation().state as { from?: string } | null;
  const to = state?.from ?? "/dashboard";
  const [session, setSession] = useState<Session | null>(null);
  const [email, setEmail] = useState(""), [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const signup = mode === "signup";
  useEffect(() => {
    account.session().then(setSession, (e) => { if (e instanceof ApiError && e.status === 404) setSession(OFF); else setErr(errText(e)); });
  }, []);
  if (session?.email) return <Navigate to={to} replace />;

  const submit = async (e: FormEvent) => {
    e.preventDefault(); setBusy(true); setErr("");
    try { await (signup ? account.signup : account.login)(email, password); nav(to, { replace: true }); }
    catch (e) { setErr(errText(e)); setBusy(false); }
  };
  const closed = session && (!session.accounts || (signup && !session.signup));
  return (
    <main className="acct auth">
      <Link to="/" className="brand">LIMINAL</Link>
      <h1>{signup ? "Create an account" : "Sign in"}</h1>
      {closed ? (
        <p className="dim">{session.accounts ? "New accounts are not open on this server. Ask its operator for one."
          : "Accounts are not turned on for this server. API keys keep working as before."}</p>
      ) : (
        <form onSubmit={submit}>
          <label>Email<input type="email" name="email" autoComplete="username" required autoFocus
            value={email} onChange={(e) => setEmail(e.target.value)} /></label>
          <label>Password<input type="password" name="password" required minLength={signup ? 10 : undefined} maxLength={200}
            autoComplete={signup ? "new-password" : "current-password"} aria-describedby={signup ? "pw-hint" : undefined}
            value={password} onChange={(e) => setPassword(e.target.value)} /></label>
          {signup && <p id="pw-hint" className="dim small">At least 10 characters.</p>}
          {err && <p className="err" role="alert">{err}</p>}
          <button className="primary" disabled={busy}>{busy ? "One moment…" : signup ? "Create account" : "Sign in"}</button>
        </form>
      )}
      {signup ? <p className="dim">Have an account? <Link to="/login" state={state}>Sign in</Link></p>
        : session?.signup && <p className="dim">New here? <Link to="/signup" state={state}>Create an account</Link></p>}
      {!signup && session?.accounts && <p className="dim small">Forgot your password? The operator of this server can reset it.</p>}
    </main>
  );
}
