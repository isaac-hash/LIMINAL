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

// Calls made as the signed-in account: the session cookie identifies the browser. They never send an API key (the demo
// page may have set one, and a key would win over the session). The X-Liminal-App header is required for changes.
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
export interface Session { accounts: boolean; signup: boolean; email: string | null }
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
  signup: (email: string, password: string) => asAccount<{ email: string }>("/v1/auth/signup", "POST", { email, password }),
  login: (email: string, password: string) => asAccount<{ email: string }>("/v1/auth/login", "POST", { email, password }),
  logout: () => asAccount<{ ok: boolean }>("/v1/auth/logout", "POST"),
  usage: () => asAccount<Usage>("/v1/usage"),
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
