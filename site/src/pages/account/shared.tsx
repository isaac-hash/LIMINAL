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
/** A UTC day such as 2026-12-28, as "Dec 28". */
export const dayName = (d: string) =>
  new Date(d + "T00:00:00Z").toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
export const when = (ts: number) =>
  new Date(ts * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

/** Save text as a file. It is made in the browser; nothing is sent to the server. */
function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const a = document.createElement("a");
  a.href = url; a.download = name;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** The downloaded file: the key with what is needed to use it. Only letters and digits of the name go in the file name. */
export const keyFile = (name: string, key: string) => ({
  name: `liminal-key-${name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-+|-+$/g, "") || "new"}.txt`,
  text: `LIMINAL API key\nName: ${name}\nKey: ${key}\nBase URL: ${location.origin}/v1\n\nKeep this file private: anyone with the key can use it and spend its credit.\n`,
});

/** A secret the server cannot show again: a new API key or a temporary password. `file` adds a Download button. */
export function Secret({ title, note, value, file, done }: { title: string; note: string; value: string; file?: { name: string; text: string }; done: () => void }) {
  const [copied, setCopied] = useState<"" | "yes" | "no">("");
  const copy = () => navigator.clipboard.writeText(value).then(() => setCopied("yes"), () => setCopied("no"));
  return (
    <section className="panel fresh" role="status">
      <h2>{title}</h2>
      <p>{note}</p>
      <div className="row"><code>{value}</code><button className="primary" onClick={copy}>{copied === "yes" ? "Copied" : "Copy"}</button>{file && <button className="quiet" onClick={() => download(file.name, file.text)}>Download</button>}<button className="quiet" onClick={done}>I have saved it</button></div>
      {copied === "no" && <p className="err">The browser blocked copying. Select the text and copy it by hand.</p>}
    </section>
  );
}

export function Problem({ text, retry }: { text: string; retry?: () => void }) {
  return <p className="err" role="alert">{text} {retry && <button className="link" onClick={retry}>Try again</button>}</p>;
}
