// Runs at the end of every build (vite.config.ts). Many crawlers and AI assistants do not run JavaScript, so this writes:
// - one HTML file per page in src/seo.json, with its own title, description and link-preview tags; the public pages also
//   carry their text. The API serves /demo from demo.html, and 404.html (status 404) for any address without a file.
// - robots.txt, sitemap.xml and llms.txt (a summary for AI assistants), with the site's address from src/seo.json.
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, extname, join } from "node:path";
import react from "@vitejs/plugin-react";
import { createElement } from "react";
import { renderToString } from "react-dom/server";
import { createServer } from "vite";

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
const TEXT: Record<string, string> = { "/": "/src/pages/landing/Landing.jsx", "/demo": "/src/pages/demo/Demo.tsx", "/guide": "/src/pages/guide/Guide.tsx" };

export async function prerender(root: string, out: string) {
  const { site, pages, verify } = JSON.parse(readFileSync(join(root, "src/seo.json"), "utf8")) as
    { site: string; verify: Record<string, string>; pages: { path: string; index: boolean; title: string; description: string }[] };
  const routes = [...readFileSync(join(root, "src/App.tsx"), "utf8").matchAll(/path="(\/[^"]*)"/g)].map((m) => m[1]);
  const missing = routes.filter((r) => !pages.some((p) => p.path === r));
  if (missing.length) throw new Error(`add ${missing.join(", ")} to src/seo.json: a page that is not there is served as "not found"`);

  const shell = readFileSync(join(out, "index.html"), "utf8");
  // the page's own CSS and code, asked for at once, so its text is never shown without its styles
  const files = (source: string) => readdirSync(join(out, "assets")).filter((f) => f.startsWith(`${basename(source, extname(source))}-`))
    .map((f) => f.endsWith(".css") ? `<link rel="stylesheet" crossorigin href="/assets/${f}">` : `<link rel="modulepreload" crossorigin href="/assets/${f}">`);
  const home = pages.find((p) => p.path === "/")!;
  const html = (p: { path?: string; index: boolean; title: string; description: string }, body = "") => {
    const url = site + (p.path ?? "/"), t = esc(p.title), d = esc(p.description);
    const tags = [`<title>${t}</title>`, `<meta name="description" content="${d}">`,
      ...(p.index ? [`<link rel="canonical" href="${url}">`, `<meta property="og:type" content="website">`,
        `<meta property="og:site_name" content="LIMINAL">`, `<meta property="og:title" content="${t}">`,
        `<meta property="og:description" content="${d}">`, `<meta property="og:url" content="${url}">`,
        `<meta property="og:image" content="${site}/og.png?v=3">`, `<meta property="og:image:width" content="1200">`,
        `<meta property="og:image:height" content="630">`, `<meta property="og:image:alt" content="Cheap models guess. LIMINAL decides.">`,
        `<meta name="twitter:card" content="summary_large_image">`] : [`<meta name="robots" content="noindex">`]),
      // proof of ownership for Google Search Console and Bing Webmaster Tools
      ...(p.path === "/" ? Object.entries(verify).filter(([, v]) => v).map(([k, v]) => `<meta name="${k}" content="${esc(v)}">`) : []),
      ...(p.path === "/" ? [`<script type="application/ld+json">${JSON.stringify(facts(site, home.description, JSON.parse(readFileSync(join(root, "src/pages/landing/faq.json"), "utf8")))).replace(/</g, "\\u003c")}</script>`] : [])];
    const page = shell.replace(/<title>[\s\S]*?<\/title>\s*<meta name="description"[^>]*>/, () => tags.join("\n"))
      .replace("</head>", () => [...(TEXT[p.path ?? ""] ? files(TEXT[p.path!]) : []), "</head>"].join("\n"))     // last, as when loaded on demand
      .replace('<div id="root"></div>', () => `<div id="root">${body}</div>`);
    if (!page.includes(tags[0]) || !page.includes(`<div id="root">${body}</div>`)) throw new Error("index.html changed: prerender.ts no longer finds its places");
    return page;
  };

  const vite = await createServer({ root, configFile: false, plugins: [react()], appType: "custom", logLevel: "error",
    server: { middlewareMode: true, hmr: false, ws: false }, optimizeDeps: { noDiscovery: true } });
  try {
    const { StaticRouter } = await import("react-router-dom");
    for (const p of pages) {
      const body = TEXT[p.path] ? renderToString(createElement(StaticRouter, { location: p.path },
        createElement((await vite.ssrLoadModule(TEXT[p.path])).default))) : "";
      writeFileSync(join(out, p.path === "/" ? "index.html" : `${p.path.slice(1)}.html`), html(p, body));
    }
  } finally { await vite.close(); }
  writeFileSync(join(out, "404.html"), html({ index: false, title: "Page not found | LIMINAL", description: "This page does not exist." }));

  writeFileSync(join(out, "robots.txt"), `User-agent: *\nAllow: /\nAllow: /v1/demo\nDisallow: /v1/\n\nSitemap: ${site}/sitemap.xml\n`);
  writeFileSync(join(out, "sitemap.xml"), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n`
    + pages.filter((p) => p.index).map((p) => `  <url><loc>${site}${p.path}</loc></url>\n`).join("") + "</urlset>\n");
  writeFileSync(join(out, "llms.txt"), readFileSync(join(root, "tools/llms.txt"), "utf8").replaceAll("{site}", site));
}

/** What the site is, for search engines (schema.org). Only facts the pages show. */
function facts(site: string, description: string, faq: { q: string; a: string }[]) {
  return { "@context": "https://schema.org", "@graph": [
    { "@type": "Organization", "@id": `${site}/#org`, name: "LIMINAL", url: `${site}/`, logo: `${site}/icon-512.png?v=3` },
    { "@type": "WebSite", "@id": `${site}/#site`, name: "LIMINAL", url: `${site}/`, publisher: { "@id": `${site}/#org` } },
    { "@type": "WebAPI", "@id": `${site}/#api`, name: "LIMINAL API", description, url: `${site}/`, documentation: `${site}/guide`,
      provider: { "@id": `${site}/#org` },
      offers: [["liminal/decide", "0.10", "1,000 calls"], ["liminal/documents", "0.10", "1,000 documents read"],
        ["liminal/documents with your own model key", "0.03", "1,000 documents read"]].map(([name, price, unitText]) => ({ "@type": "Offer", name,
        priceSpecification: { "@type": "UnitPriceSpecification", price, priceCurrency: "USD", unitText } })) },
    { "@type": "FAQPage", "@id": `${site}/#faq`, mainEntity: faq.map((x) => ({ "@type": "Question", name: x.q, acceptedAnswer: { "@type": "Answer", text: x.a } })) }] };
}
