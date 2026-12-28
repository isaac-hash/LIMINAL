# LIMINAL web app

React (Vite + TypeScript, React Router). Landing page, live demo, sign-in, dashboard (credit and
usage by model), request and memory history, API keys. Planned: docs.

```bash
cd site
npm install
npm run dev          # http://localhost:5173 - API calls go to http://127.0.0.1:8088 (set LIMINAL_API to change)
npm run build        # -> site/dist, which the API serves at / (with every app route falling back to index.html)
```

- `src/App.tsx`: routes. Add a page under `src/pages/<name>/` and a `<Route>` here, and its title and description in
  `src/seo.json` (`verify` holds the Google and Bing ownership codes; the build stops if one is missing). `site` there is the public address: change it when the domain changes.
- `tools/prerender.ts`: runs at the end of the build. Writes one HTML file per page with its own title and link-preview tags
  (and the text of `/`, `/demo` and `/guide`, for crawlers that do not run JavaScript), `robots.txt`, `sitemap.xml`, and `llms.txt` from `tools/llms.txt`.
- `public/`: favicon, app icons and `og.png` (the link-preview image).
- `src/lib/api.ts`: typed client for the API (`health`, `models`, `usage`, memory). Pages call the API with relative
  URLs, so the same build works on any host the API runs on.
- `src/pages/account/`: `Login.tsx` (`/login`, `/signup`), `AccountLayout.tsx` (header, and the guard that sends signed-out
  visitors to `/login`), `Dashboard.tsx`, `History.tsx`, `Keys.tsx`, `Auth.tsx` (the frame and password box of the sign-in pages), `shared.tsx` (`useLoad`, formatting). They use the
  `account` client in `api.ts`, which signs in with a cookie and never sends an API key. The server needs
  `LIMINAL_BILLING=1` (see the main README, "Accounts"). Backend: `liminal_api/account_routes.py`, `accounts.py`.
  `Admin.tsx` (`/admin`) is for the emails in `LIMINAL_ADMIN_EMAIL`; backend `liminal_api/admin_routes.py`.
  `Globe.tsx` draws the map of `world-atlas` with `d3-geo` and is loaded only there; `src/lib/countries.ts` is made by
  `tools/make_countries.mjs`.
- `src/pages/landing/`: the landing page. `Landing.jsx` (markup, generated once from the Design file by
  `tools/to_jsx.py`, now edited by hand), `landingLogic.js` (its animations and interactions), `landing.css`.
