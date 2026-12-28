import { useId, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import "./account.css";
import "./auth.css";

/** One real liminal/decide answer (site/tools/demo_recorded.json): two sources agree, a third does not. */
const CLAIMS = [
  { y: 0, who: "SMEDAN/NBS survey", says: "39,654,385", kept: true },
  { y: 104, who: "Guardian.ng, citing it", says: "39,700,000", kept: true },
  { y: 208, who: "A startup blog post", says: "73,000,000", kept: false },
];

function Verdict() {
  return (
    <svg className="verdict" viewBox="0 0 620 290" role="img"
      aria-label="How many small businesses are in Nigeria? Two sources say about 39.7 million and a blog post says 73 million. LIMINAL answers 39,654,385 and marks it Trust.">
      {CLAIMS.map((c, i) => <path key={c.y} pathLength={1} className={c.kept ? "flow" : "flow out"} style={{ animationDelay: `${0.3 + i * 0.15}s` }}
        d={`M250 ${c.y + 41} C 320 ${c.y + 41}, 300 145, 370 145`} />)}
      {CLAIMS.map((c) => <g key={c.y} className={c.kept ? "claim" : "claim out"} transform={`translate(0 ${c.y})`}>
        <rect width="250" height="82" rx="18" /><text x="20" y="32" className="who">{c.who}</text><text x="20" y="62" className="says">{c.says}</text></g>)}
      <g className="answer" transform="translate(370 74)">
        <rect width="250" height="142" rx="22" />
        <rect className="mark" x="22" y="22" width="68" height="28" rx="14" /><text x="56" y="41" textAnchor="middle" className="label">Trust</text>
        <text x="22" y="92" className="value">39,654,385</text><text x="22" y="118" className="who">small businesses in Nigeria</text>
      </g>
    </svg>
  );
}

/** The page around sign-in, sign-up and choosing a password: the form, next to what LIMINAL does. */
export function AuthPage({ title, lede, children }: { title: string; lede?: ReactNode; children: ReactNode }) {
  return (
    <div className="acct authpage">
      <main>
        <Link to="/" className="brand">LIMINAL</Link>
        <div className="authform">
          <h1>{title}</h1>
          {lede && <p className="lede">{lede}</p>}
          {children}
        </div>
      </main>
      <aside><Verdict /><p>Your sources disagree. LIMINAL tells you which one to believe.</p></aside>
    </div>
  );
}

/** A password box with a button to show what was typed. `least`: a new password, with its minimum length. */
export function Password({ label, value, set, least, focus }: { label: string; value: string; set: (v: string) => void; least?: number; focus?: boolean }) {
  const [shown, setShown] = useState(false), id = useId();
  const enough = least !== undefined && value.length >= least;
  return (
    <div className="field-pw">
      <label htmlFor={id}>{label}</label>
      <div className="pw">
        <input id={id} type={shown ? "text" : "password"} name="password" required minLength={least} maxLength={200} autoFocus={focus} spellCheck={false} autoCapitalize="none"
          autoComplete={least ? "new-password" : "current-password"} aria-describedby={least ? `${id}-hint` : undefined} value={value} onChange={(e) => set(e.target.value)} />
        <button type="button" aria-label={`${shown ? "Hide" : "Show"} ${label.toLowerCase()}`} onClick={() => setShown(!shown)}>{shown ? "Hide" : "Show"}</button>
      </div>
      {least && <p id={`${id}-hint`} className={`small ${enough ? "ok" : "dim"}`}>{enough ? "✓ " : ""}At least {least} characters</p>}
    </div>
  );
}
