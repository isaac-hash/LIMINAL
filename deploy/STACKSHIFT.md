# Deploying on StackShift

One project (built from this repo's `Dockerfile`) and one PostgreSQL database, on the Ignite plan. Written from the first
deploy on 2026-12-29; screens may have changed since.

1. Create a project from GitHub: this repo, branch `main`. The form detects FastAPI and has no Docker choice; create the
   project anyway. That first build fails, because the FastAPI builder does not install PyTorch.
2. **Settings → Build and deploy**: choose **Use a Dockerfile** (path `Dockerfile`), empty **Start**, set **Port** to `8088`.
3. **Settings → Health and recovery**: path `/health`.
4. If it asks about writable storage at `/app/src/lib`, choose Temporary: the app writes nothing there.
5. **Database**: PostgreSQL 17, Starter, Private, connected to this project. It adds `DATABASE_URL`. Switch on daily backups.
   Without `DATABASE_URL`, accounts, balances and memory are lost at the next deploy.
6. **Variables**: `LIMINAL_BILLING=1`, `LIMINAL_SIGNUP=1`, `LIMINAL_THREADS=1`, `LIMINAL_DB_POOL=5`,
   `FORWARDED_ALLOW_IPS=10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10,127.0.0.1`, `LIMINAL_ADMIN_EMAIL`, a temporary
   `LIMINAL_ADMIN_PASSWORD` (10+ characters) and, for `liminal/documents`, `OPENROUTER_API_KEY`.
7. Deploy, then check `/ready`: it must say `"ok":true` and `"database":"postgres"`.
8. Sign in at `/login`, choose your own password, then delete `LIMINAL_ADMIN_PASSWORD`.

Leave `LIMINAL_COUNTRY_HEADER` unset: no proxy here names the caller's country, so a caller could forge it.
If the address changes, update `site/src/seo.json` and `liminal_api/skill/liminal/SKILL.md`, and verify the new address in
Google Search Console.
