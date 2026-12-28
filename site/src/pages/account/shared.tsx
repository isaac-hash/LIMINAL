import { useCallback, useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";
import { ApiError } from "../../lib/api";

export interface AccountContext { email: string; signedOut: () => void }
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

export function Problem({ text, retry }: { text: string; retry?: () => void }) {
  return <p className="err" role="alert">{text} {retry && <button className="link" onClick={retry}>Try again</button>}</p>;
}
