import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
import { prerender } from "./tools/prerender";

// In development the API runs separately (python -m uvicorn liminal_api.app:app --port 8088);
// these paths are passed through to it, so the app calls the API with the same relative URLs as in production.
const API = process.env.LIMINAL_API ?? "http://127.0.0.1:8088";

let out = "";
export default defineConfig({
  plugins: [react(), {
    name: "prerender", apply: "build",
    configResolved: (c) => { out = resolve(c.root, c.build.outDir); },
    closeBundle: () => prerender(import.meta.dirname, out),
  }],
  server: {
    port: 5173,
    proxy: Object.fromEntries(["/v1", "/health", "/ready", "/skill.md"].map((p) => [p, { target: API, changeOrigin: true }])),
  },
  build: { outDir: "dist", sourcemap: false },
});
