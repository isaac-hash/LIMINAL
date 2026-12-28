import { useState } from "react";
import { admin } from "../../lib/api";
import { COUNTRIES, countryName } from "../../lib/countries";
import { errText } from "./shared";

export function CountrySelect({ value, set, required, label, focus, blur }: {
  value: string; set: (code: string) => void; required?: boolean; label?: string; focus?: boolean; blur?: () => void }) {
  return (
    <select value={value} required={required} aria-label={label} autoFocus={focus} onBlur={blur} onChange={(e) => set(e.target.value)}>
      <option value="">{required ? "Choose a country" : "Not set"}</option>
      {COUNTRIES.map((c) => <option key={c.code} value={c.code}>{c.name}</option>)}
    </select>
  );
}

/** A customer's country: text that turns into a list when clicked. `account`: an account's email, else the name of a key without one. */
export function CountryEdit({ who, account, country, changed }: { who: string; account: boolean; country: string | null; changed: () => void }) {
  const [open, setOpen] = useState(false), [err, setErr] = useState("");
  const save = async (code: string) => {
    setOpen(false); setErr("");
    try { await (account ? admin.accountCountry(who, code) : admin.keyCountry(who, code)); changed(); } catch (e) { setErr(errText(e)); }
  };
  if (open) return <CountrySelect value={country ?? ""} set={save} focus blur={() => setOpen(false)} label={`Country of ${who}`} />;
  return <><button className="link country" title="Change the country" onClick={() => setOpen(true)}>{country ? countryName(country) : "Set country"}</button>
    {err && <span className="err small" role="alert"> {err}</span>}</>;
}
