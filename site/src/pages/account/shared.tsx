import { useCallback, useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";
import { ApiError } from "../../lib/api";

export interface AccountContext { email: string; admin: boolean; signedOut: () => void }
export const useAccount = () => useOutletContext<AccountContext>();

export const errText = (e: unknown) =>
  e instanceof ApiError ? e.message : "Could not reach the API. Check your connection and try again.";

/** Load data for a page; an expired session goes back to sign-in. `reload` keeps the old data on screen. */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[]) {
  const { signedOut } = useAccount();
  const [data, setData] = useState<T | null>(null), [error, setError] = useState(""), [turn, setTurn] = useState(0);
  useEffect(() => { setData(null); }, deps);
  useEffect(() => {
    let live = true;
    setError("");
    load().then((d) => { if (live) setData(d); }, (e) => {
      if (!live) return;
      if (e instanceof ApiError && e.status === 401) signedOut(); else setError(errText(e));
    });
    return () => { live = false; };
  }, [...deps, turn]);
  return { data, setData, error, reload: useCallback(() => setTurn((t) => t + 1), []) };
}

/** Calls cost fractions of a cent, so small amounts keep enough digits to be true. */
export const usd = (n: number) =>
  "$" + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: Math.abs(n) < 1 ? 5 : 4 });
export const when = (ts: number) =>
  new Date(ts * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

/** A secret the server cannot show again: a new API key or a temporary password. */
export function Secret({ title, note, value, done }: { title: string; note: string; value: string; done: () => void }) {
  const [copied, setCopied] = useState<"" | "yes" | "no">("");
  const copy = () => navigator.clipboard.writeText(value).then(() => setCopied("yes"), () => setCopied("no"));
  return (
    <section className="panel fresh" role="status">
      <h2>{title}</h2>
      <p>{note}</p>
      <div className="row"><code>{value}</code><button className="primary" onClick={copy}>{copied === "yes" ? "Copied" : "Copy"}</button><button className="quiet" onClick={done}>I have saved it</button></div>
      {copied === "no" && <p className="err">The browser blocked copying. Select the text and copy it by hand.</p>}
    </section>
  );
}

export function Problem({ text, retry }: { text: string; retry?: () => void }) {
  return <p className="err" role="alert">{text} {retry && <button className="link" onClick={retry}>Try again</button>}</p>;
}
