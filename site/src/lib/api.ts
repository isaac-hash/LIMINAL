// Typed client for the LIMINAL API, for the app's own pages (dashboard, usage, history).
// Same-origin in production (FastAPI serves this app); proxied to the API by Vite in development.

export class ApiError extends Error {
  constructor(public status: number, message: string, public type?: string, public requestId?: string) { super(message); }
}

let apiKey: string | null = null;
export const setApiKey = (key: string | null) => { apiKey = key; };

async function call<T>(path: string, init: RequestInit = {}, key = apiKey): Promise<T> {
  const headers = new Headers(init.headers);
  if (key) headers.set("Authorization", `Bearer ${apiKey}`);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const r = await fetch(path, { ...init, headers });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, body?.error?.message ?? r.statusText, body?.error?.type, r.headers.get("x-request-id") ?? undefined);
  return body as T;
}

// Calls made as the signed-in account: the session cookie identifies the browser. They never send an API key (a key
// would win over the session). The X-Liminal-App header is required for changes.
function asAccount<T>(path: string, method = "GET", body?: object): Promise<T> {
  return call<T>(path, { method, headers: { "X-Liminal-App": "1" }, body: body && JSON.stringify(body) }, null);
}
const query = (q: Record<string, string | number | null | undefined>) =>
  new URLSearchParams(Object.entries(q).filter(([, v]) => v != null && v !== "").map(([k, v]) => [k, String(v)])).toString();

export interface ModelCard { id: string; description: string; pricing: { request: string } }
export interface Usage {
  metered: boolean;
  credit_remaining_usd?: number | null;
  by_model?: Record<string, { requests: number; documents: number; charged_usd: number }>;
  daily?: Day[]; // the signed-in account only: the last 30 days, UTC
}
export interface Day { date: string; requests: number; charged_usd: number }
export interface Session { accounts: boolean; signup: boolean; email: string | null; admin: boolean; must_change_password: boolean }
export type Settings = Record<string, { value: string | number | boolean; from: "key" | "server" | "environment" | "default" }>;
export interface AdminKey {
  name: string; label: string | null; hint: string | null; account: string | null; active: boolean; created: number;
  credit_usd: number; records: number | null; requests: number; charged_usd: number; last_used: number | null; own_settings: number; country: string | null;
}
export interface Customer { name: string; account: boolean; credit_usd: number; requests: number; charged_usd: number; charged_7d_usd: number; low: boolean; country: string | null }
/** country: null = not known. */
export interface Place { country: string | null; requests: number; customers: number; charged_usd: number }
export type PlaceBy = "customer" | "request";
export interface Overview {
  daily: Day[]; by_model: NonNullable<Usage["by_model"]>; upstream_cost_usd: number; // all of the last 30 days, UTC
  customers: Customer[]; customers_total: number; customers_7d: number; accounts: number; active_keys: number; credit_held_usd: number;
  countries: Record<PlaceBy, Place[]>; locates_requests: boolean;
}
export interface EvalRun {
  ts: number; who: string; suite: string; version: string; total: number; correct: number; trusted: number; trusted_wrong: number;
  seconds: number; cost_usd: number; misses: { question: string; expected: string; got: string; trusted: boolean }[];
}
export interface Suite { suite: string; questions: number; version: string; runs: EvalRun[] }
export interface TrustDay { date: string; trust: number; check: number; unknown: number }
export interface AdminAccount { email: string; credit_usd: number; created: number; temporary_password: boolean; active_keys: number; admin: boolean; country: string | null }
export interface CreditRequest { amount_usd: number; note: string; ts: number }
export interface OpenCreditRequest extends CreditRequest { email: string; credit_usd: number }
export interface Change { id: number; ts: number; who: string; action: string; target: string; old: string | null; new: string | null }
export interface AccountKey {
  id: string; label: string; hint: string | null; active: boolean; created: number;
  last_used: number | null; requests: number; charged_usd: number;
}
export interface RequestRow {
  id: number; ts: number; model: string; documents: number; verify: boolean; byok: boolean;
  charged_usd: number; request_id: string | null; key: string;
}
export interface FactRow { namespace: string; key: string; records: number; last_recorded: number }
export interface HistoryRecord { id: number; value: string; source: string; step: number | null; quote: string }
export interface MemoryFact {
  key: string; records: number; value: string | null; decision: "trust" | "check" | "unknown"; why: string;
  other_values?: string[]; supported_by?: { source: string; step: number | null; quote: string }[];
}

export interface Candidate { value: number; probability: number; supported_by: { source: string; source_type?: string }[] }
export interface Decision {
  quantity: string; label: string | null; value: number | null; trust: "trust" | "check"; confidence: number;
  reasons: string[]; candidates: Candidate[];
  excluded?: { claim: number; source: string; value: number; reason: string; by: string }[];
}
export interface DecideResult { model: string; decisions: Decision[]; warnings?: string[] }
export interface MemoryRecord { namespace?: string; key: string; value: string; source: "tool" | "user" | "correction" | "agent" | "plan"; step?: number; quote?: string }

export const account = {
  session: () => asAccount<Session>("/v1/auth/session"),
  signup: (email: string, password: string, country: string) => asAccount<{ email: string }>("/v1/auth/signup", "POST", { email, password, country }),
  login: (email: string, password: string) => asAccount<{ email: string }>("/v1/auth/login", "POST", { email, password }),
  logout: () => asAccount<{ ok: boolean }>("/v1/auth/logout", "POST"),
  choosePassword: (password: string) => asAccount<{ email: string }>("/v1/auth/password", "POST", { password }),
  usage: () => asAccount<Usage>("/v1/usage"),
  creditRequest: () => asAccount<{ request: CreditRequest | null }>("/v1/account/credit-request"),
  askForCredit: (amount: number, note: string) => asAccount<{ request: CreditRequest | null }>("/v1/account/credit-request", "POST", { amount, note }),
  keys: () => asAccount<{ keys: AccountKey[] }>("/v1/account/keys"),
  createKey: (label: string) => asAccount<{ id: string; label: string; key: string }>("/v1/account/keys", "POST", { label }),
  claimKey: (key: string) => asAccount<{ id: string; credit_moved_usd: number }>("/v1/account/keys/claim", "POST", { key }),
  renameKey: (id: string, label: string) => asAccount<{ ok: boolean }>(`/v1/account/keys/${encodeURIComponent(id)}`, "PATCH", { label }),
  revokeKey: (id: string) => asAccount<{ ok: boolean }>(`/v1/account/keys/${encodeURIComponent(id)}`, "DELETE"),
  requests: (key_id: string, before: number | null) =>
    asAccount<{ requests: RequestRow[]; next: number | null }>(`/v1/account/requests?${query({ key_id, before })}`),
  memory: (key_id: string, offset: number) =>
    asAccount<{ facts: FactRow[]; next: number | null }>(`/v1/account/memory?${query({ key_id, offset })}`),
  memoryFact: (key_id: string, namespace: string, key: string) =>
    asAccount<{ current: MemoryFact; records: HistoryRecord[] }>(`/v1/account/memory/fact?${query({ key_id, namespace, key })}`),
};

/** The admin page. The server answers 404 to everyone whose email is not in LIMINAL_ADMIN_EMAIL. `key` = a key's name. */
export const admin = {
  overview: (country?: string, by?: PlaceBy) => asAccount<Overview>(`/v1/admin/overview?${query({ country, by })}`),
  quality: () => asAccount<{ suites: Suite[]; live: { daily: TrustDay[]; by_model: Record<string, Omit<TrustDay, "date">> } }>("/v1/admin/quality"),
  runQuality: (suite: string) => asAccount<EvalRun>("/v1/admin/quality/run", "POST", { suite }),
  settings: (key?: string) => asAccount<{ settings: Settings }>(`/v1/admin/settings?${query({ key })}`),
  setSetting: (name: string, value: string, key?: string) =>
    asAccount<{ settings: Settings }>(`/v1/admin/settings/${name}`, "PUT", { value, key: key ?? null }),
  resetSetting: (name: string, key?: string) => asAccount<{ settings: Settings }>(`/v1/admin/settings/${name}?${query({ key })}`, "DELETE"),
  keys: (search: string, offset: number) => asAccount<{ keys: AdminKey[]; next: number | null }>(`/v1/admin/keys?${query({ search, offset })}`),
  createKey: (name: string, credit: number, country: string) => asAccount<{ name: string; key: string }>("/v1/admin/keys", "POST", { name, credit, country: country || null }),
  keyCountry: (name: string, country: string) => asAccount<{ country: string | null }>("/v1/admin/keys/country", "POST", { name, country: country || null }),
  accountCountry: (email: string, country: string) => asAccount<{ country: string | null }>("/v1/admin/accounts/country", "POST", { email, country: country || null }),
  topUpKey: (name: string, amount: number) => asAccount<{ credit_usd: number }>("/v1/admin/keys/top-up", "POST", { name, amount }),
  setActive: (name: string, active: boolean) => asAccount<{ active: boolean }>("/v1/admin/keys/active", "POST", { name, active }),
  accounts: (search: string, offset: number) =>
    asAccount<{ accounts: AdminAccount[]; next: number | null }>(`/v1/admin/accounts?${query({ search, offset })}`),
  createAccount: (email: string, credit: number, country: string) =>
    asAccount<{ email: string; password: string }>("/v1/admin/accounts", "POST", { email, credit, country: country || null }),
  topUpAccount: (email: string, amount: number) => asAccount<{ credit_usd: number }>("/v1/admin/accounts/top-up", "POST", { email, amount }),
  creditRequests: () => asAccount<{ requests: OpenCreditRequest[]; total: number }>("/v1/admin/credit-requests"),
  dismissCreditRequest: (email: string) => asAccount<{ ok: boolean }>("/v1/admin/credit-requests/dismiss", "POST", { email }),
  changes: (before: number | null) => asAccount<{ changes: Change[]; next: number | null }>(`/v1/admin/changes?${query({ before })}`),
};

export type DemoStep = { kind: "record"; rec: MemoryRecord } | { kind: "ask"; keys: string[]; note: string };
export interface DemoCase {
  id: string; title: string; blurb: string;
  request: { claims: { quantity: string; value: number; source: string; source_type: string; scope?: Record<string, string> }[] };
}

/** The public demo page: the server's own examples, run without a key. `step` = the question's place in `memory`. */
export const demo = {
  examples: () => call<{ decide: DemoCase[]; memory: DemoStep[] }>("/v1/demo", {}, null),
  decide: (id: string) => call<DecideResult>(`/v1/demo/decide/${encodeURIComponent(id)}`, { method: "POST" }, null),
  memory: (step: number) => call<{ facts: MemoryFact[] }>(`/v1/demo/memory/${step}`, { method: "POST" }, null),
};

export const api = {
  decide: async (request: object, model = "liminal/decide") => {
    const r = await call<{ liminal: DecideResult }>("/v1/chat/completions", {
      method: "POST", body: JSON.stringify({ model, messages: [{ role: "user", content: JSON.stringify(request) }] }) });
    return r.liminal;
  },
  memoryRecord: (records: MemoryRecord[]) =>
    call<{ recorded: number; ids: number[] }>("/v1/memory/record", { method: "POST", body: JSON.stringify({ records }) }),
  memoryForget: (namespace: string) =>
    call<{ deleted: number }>(`/v1/memory?namespace=${encodeURIComponent(namespace)}`, { method: "DELETE" }),
  health: () => call<{ ok: boolean; models: string[] }>("/health"),
  models: () => call<{ data: ModelCard[] }>("/v1/models"),
  usage: () => call<Usage>("/v1/usage"),
  memoryCurrent: (namespace: string, keys: string[], as_of?: number) =>
    call<{ namespace: string; facts: MemoryFact[] }>("/v1/memory/current", {
      method: "POST", body: JSON.stringify({ namespace, keys, ...(as_of != null ? { as_of } : {}) }) }),
  memoryHistory: (namespace: string, key: string) =>
    call<{ records: { id: number; value: string; source: string; step: number | null; quote: string }[] }>(
      `/v1/memory/history?namespace=${encodeURIComponent(namespace)}&key=${encodeURIComponent(key)}`),
};
