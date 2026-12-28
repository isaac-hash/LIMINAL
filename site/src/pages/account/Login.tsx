import { useEffect, useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { account, ApiError, type Session } from "../../lib/api";
import { AuthPage, Password } from "./Auth";
import { CountrySelect } from "./Country";
import { errText } from "./shared";

const OFF: Session = { accounts: false, signup: false, email: null, admin: false, must_change_password: false };

export default function Login({ mode }: { mode: "login" | "signup" }) {
  const nav = useNavigate(), state = useLocation().state as { from?: string } | null;
  const to = state?.from ?? "/dashboard";
  const [session, setSession] = useState<Session | null>(null);
  const [email, setEmail] = useState(""), [password, setPassword] = useState(""), [country, setCountry] = useState("");
  const [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const signup = mode === "signup";
  useEffect(() => {
    account.session().then(setSession, (e) => { if (e instanceof ApiError && e.status === 404) setSession(OFF); else setErr(errText(e)); });
  }, []);
  if (session?.email) return <Navigate to={to} replace />;

  const submit = async (e: FormEvent) => {
    e.preventDefault(); setBusy(true); setErr("");
    try { await (signup ? account.signup(email, password, country) : account.login(email, password)); nav(to, { replace: true }); }
    catch (e) { setErr(errText(e)); setBusy(false); }
  };
  const closed = session && (!session.accounts || (signup && !session.signup));
  return (
    <AuthPage title={signup ? "Create your account" : "Sign in"}
      lede={closed ? undefined : signup ? "You get a dashboard and your own API keys. Accounts start without credit." : "Your API keys, usage and memory history."}>
      {closed ? (
        <p className="lede">{session.accounts ? "New accounts are not open on this server. Ask whoever runs it for one."
          : "Accounts are not turned on for this server. API keys keep working as before."}</p>
      ) : (
        <form onSubmit={submit}>
          <label>Email<input type="email" name="email" autoComplete="username" required autoFocus
            value={email} onChange={(e) => setEmail(e.target.value)} /></label>
          <Password label="Password" value={password} set={setPassword} least={signup ? 10 : undefined} />
          {signup && <label>Country<CountrySelect value={country} set={setCountry} required /></label>}
          {err && <p className="err" role="alert">{err}</p>}
          <button className="primary" disabled={busy}>{busy ? "One moment…" : signup ? "Create account" : "Sign in"}</button>
        </form>
      )}
      {signup ? <p className="foot">Already have an account? <Link to="/login" state={state}>Sign in</Link></p>
        : session?.signup && <p className="foot">New here? <Link to="/signup" state={state}>Create an account</Link></p>}
      {!signup && session?.accounts && <p className="dim small">Forgot your password? Ask whoever runs this server to reset it.</p>}
    </AuthPage>
  );
}
