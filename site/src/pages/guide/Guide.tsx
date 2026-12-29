import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import seo from "../../seo.json";
import ex from "./examples.json";
import "./guide.css";

// The public API guide. The requests and answers in examples.json are run against the API by tests/test_site_pages.py.

const API = `${seo.site}/v1`;

/** JSON with short parts kept on one line. */
function show(v: unknown, pad = ""): string {
  const flat = JSON.stringify(v, null, 1).replace(/\n\s*/g, " ").replace(/([[{]) /g, "$1").replace(/ ([\]}])/g, "$1");
  if (typeof v !== "object" || v === null || flat.length + pad.length <= 84) return flat;
  const inner = pad + "  ", list = Array.isArray(v);
  const rows = Object.entries(v).map(([k, x]) => inner + (list ? "" : `"${k}": `) + show(x, inner));
  return `${list ? "[" : "{"}\n${rows.join(",\n")}\n${pad}${list ? "]" : "}"}`;
}

const Code = ({ name, children }: { name: string; children: string }) => (
  <figure><figcaption>{name}</figcaption><pre tabIndex={0}><code>{children}</code></pre></figure>);
const Table = ({ head, rows }: { head: string[]; rows: ReactNode[][] }) => (
  <div className="scroll" tabIndex={0}><table><thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i}>{r.map((x, j) => <td key={j}>{x}</td>)}</tr>)}</tbody></table></div>);

const PARTS = [["start", "Quick start"], ["labels", "Trust and check"], ["decide", "Conflicting figures"], ["documents", "Documents that disagree"],
  ["memory", "Agent memory"], ["price", "Price"], ["errors", "Errors and limits"], ["agents", "For coding agents"]];

const QUICK = `import json
from openai import OpenAI

client = OpenAI(base_url="${API}", api_key="lim_...")
request = {
    "claims": [
        {"quantity": "price", "value": 4200, "source": "Invoice",
         "source_type": "invoice"},
        {"quantity": "price", "value": 4800, "source": "Forum post",
         "source_type": "forum"},
    ]
}
r = client.chat.completions.create(
    model="liminal/decide",
    messages=[{"role": "user", "content": json.dumps(request)}],
)
decision = json.loads(r.choices[0].message.content)["decisions"][0]
print(decision["value"], decision["trust"])`;

const DOCS = `request = {
    "question": "When was the bridge opened?",
    "documents": ["First document...", "Second document..."],
}
r = client.chat.completions.create(
    model="liminal/documents",
    messages=[{"role": "user", "content": json.dumps(request)}],
)
result = json.loads(r.choices[0].message.content)
print(result["answers"], result["trust"])`;

export default function Guide() {
  return (
    <div className="guide">
      <nav className="top"><Link to="/" className="brand">LIMINAL</Link><span>Docs</span><Link to="/demo" className="right">Demo</Link>
        <Link to="/keys" className="key">Get an API key →</Link></nav>
      <div className="cols">
        <nav className="toc" aria-label="On this page">{PARTS.map(([id, t]) => <a key={id} href={`#${id}`}>{t}</a>)}</nav>
        <main>
          <h1>LIMINAL API guide</h1>
          <p className="lede">Send the claims, documents or facts you have. LIMINAL answers with the value to believe and whether it is safe to act on.</p>

          <h2 id="start">Quick start</h2>
          <p><Link to="/signup">Create an account</Link>, make a key on the API keys page, and use any OpenAI client with this base URL:</p>
          <Code name="Base URL">{API}</Code>
          <Code name="Python">{QUICK}</Code>
          <p>The request goes in the message as a JSON string. The answer comes back the same way, and also as an object under <code>liminal</code> in the raw response.</p>
          <Table head={["You have", "Use"]} rows={[
            ["Several figures for the same thing", <code>liminal/decide</code>],
            ["Long chains of linked figures (more than about 8 links, tested to 32)", <code>liminal/decide-2</code>],
            ["A question, and documents that may disagree", <code>liminal/documents</code>],
            ["An agent that must know what is true right now", <code>/v1/memory</code>]]} />

          <h2 id="labels">Trust and check</h2>
          <p>Every answer has a label. Build your app around it.</p>
          <Table head={["Label", "What to do"]} rows={[
            [<code>trust</code>, "Act on the value, and cite the sources that support it."],
            [<code>check</code>, "Do not present it as settled. Confirm it, find one more source, or ask a person."],
            [<code>unknown</code>, "Memory only: nothing usable has been recorded yet."]]} />

          <h2 id="decide">Decide between conflicting figures</h2>
          <p>Send one claim per source, with who said it. Here four sources disagree on how many small businesses Nigeria has:</p>
          <Code name="Request to liminal/decide">{show(ex.decide)}</Code>
          <Code name="Answer (main fields)">{show(ex.decided)}</Code>
          <p>The survey wins, and the news article supports it. The Lagos figure is set aside because it covers a different place.</p>
          <h3>Source types</h3>
          <p>The type sets how much a source counts. Pick the closest one, or send your own <code>reliability</code> between 0 and 1.</p>
          <Table head={["source_type", "Reliability"]} rows={[
            ["official, government, regulator, audited", "0.90"], ["international, research, filing, invoice", "0.72"],
            ["news, industry, survey", "0.59"], ["company, marketplace, blog, unknown", "0.43"], ["social, forum, rumour, assumed", "0.29"]]} />
          <h3>Optional fields</h3>
          <Table head={["Field", "Use it to"]} rows={[
            [<code>scope</code>, "Say what a figure counts (place, year, unit). Claims that count something else are set aside."],
            [<code>checks</code>, "Give a sum, difference or product that must hold, such as revenue minus cost."],
            [<code>bounds</code>, "Give a ceiling or floor from a wider, complete count, such as a census."],
            [<code>prefer_recent</code>, "Treat older claims as out of date, for prices and rates."]]} />

          <h2 id="documents">Answer from documents that disagree</h2>
          <p>Send a question and up to 24 documents. A language model reads each one, then LIMINAL decides.</p>
          <Code name="Python">{DOCS}</Code>
          <p>The answer lists what each document said in <code>per_document</code>. </p>
          <p>On its own, this call always returns <code>check</code>. To be able to get <code>trust</code>, add <code>"verify": true</code>: a language model also answers
            the question by itself, and the label is <code>trust</code> only when both agree. If they differ, you get the language model's answer, marked <code>check</code>.</p>
          <p>To use your own OpenRouter key, send it in the <code>X-Upstream-Key</code> header.</p>

          <h2 id="memory">Agent memory</h2>
          <p>Record facts as your agent works, and say where each came from: <code>tool</code>, <code>user</code>, <code>correction</code>, <code>agent</code> or <code>plan</code>.
            Record tool results from your code, not from what the agent says about them.</p>
          <Code name="POST /v1/memory/record">{show(ex.record)}</Code>
          <p>Before acting on a fact, ask for it:</p>
          <Code name="POST /v1/memory/current">{show(ex.ask)}</Code>
          <Code name="Answer">{show(ex.current)}</Code>
          <p>The agent believes the tests pass, but the last tool result says they failed. The answer stays <code>check</code> until a tool shows otherwise.</p>
          <p>To see every record of a key, use <code>GET /v1/memory/history</code>. To forget one, use <code>DELETE /v1/memory</code>. Both take <code>namespace</code> and <code>key</code>.</p>

          <h2 id="price">Price</h2>
          <p>Prepaid credits in US dollars, with no subscription. New accounts start with no credit: <a href="/signup">create an account</a>, then press <b>Request credit</b> on your <a href="/dashboard">dashboard</a>. We will contact you to arrange payment.</p>
          <Table head={["Call", "Price"]} rows={[
            ["liminal/decide and liminal/decide-2", "$0.10 per 1,000 calls"], ["liminal/documents", "$0.10 per 1,000 documents read"],
            ["liminal/documents with your own model key", "$0.03 per 1,000 documents read"], ["Memory: record", "$0.01 per 1,000 records"],
            ["Memory: ask", "$0.05 per 1,000 facts"]]} />
          <p>With <code>verify</code> on, documents calls cost an extra $0.50 per 1,000 calls, or $0.03 with your own model key.</p>

          <h2 id="errors">Errors and limits</h2>
          <Table head={["Status", "What to do"]} rows={[
            ["400, 422", "The request is wrong. The message names the field to fix."], ["401", "The key is missing or wrong."],
            ["402", "Out of credit. Nothing was charged. Request more on your dashboard."], ["409", "This key's memory is full. Nothing was stored."],
            ["413", "The request is too large. Split it across calls."], ["429", "Too many requests. Wait for the time in Retry-After."],
            ["500, 502, 503", "A problem on our side or at the model provider. Wait a few seconds and retry."]]} />
          <p>By default a key can make 180 decide requests, 180 memory requests and 60 documents requests a minute. If you need more, or plan a load test, ask us first. One decide call takes up to 2,000 claims.
            If you report a problem, include the <code>x-request-id</code> header from the response.</p>

          <h2 id="agents">For coding agents</h2>
          <p>Point your agent at <a href="/skill.md">skill.md</a>. It explains how to build each request and act on each answer. There is also an <a href="/docs">API reference</a> and
            an <a href="/openapi.json">OpenAPI schema</a>.</p>
        </main>
      </div>
    </div>
  );
}
