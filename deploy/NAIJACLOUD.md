# Deploying on Naija Cloud

One web service (built from this repo's `Dockerfile`) and one PostgreSQL database. Checked against
[their docs](https://naijacloud.com/docs) on 2026-12-28; screens and prices may have changed since.

## Steps

1. Create an account at naijacloud.com and a project. Everything goes in the same environment and the same region
   (free services run in `eu-west`; a database cannot change region later).
2. **New service → Database**: PostgreSQL, size Free. Then open its Settings → Backups and switch on Daily: a free
   database has no automatic backups until you do, and balances and agent memory live there.
3. **New service → Web service**: connect GitHub, give access to this private repo only, branch `main`, size Free.
   Leave the root directory, build command and start command empty, so the `Dockerfile` is used.
4. **Variables**:
   - paste `deploy/naijacloud.env.example` into the bulk editor and fill in `LIMINAL_ADMIN_EMAIL`, a temporary
     `LIMINAL_ADMIN_PASSWORD` (10+ characters) and, if you want `liminal/documents`, `OPENROUTER_API_KEY`;
   - choose **Add as DATABASE_URL** next to the database.

   `DATABASE_URL` must be there before the first real use: without it, accounts, balances and memory go to a file inside
   the container and are lost at the next deploy.
5. Create the service. The first build downloads PyTorch, so it takes several minutes.
6. Check `https://YOUR-APP.naijacloud.app/ready`: it must say `"ok":true` and `"database":"postgres"`.
7. Sign in at `/login` with the admin email, choose your own password, then empty `LIMINAL_ADMIN_PASSWORD`.

Every push to `main` deploys again. A deploy that fails leaves the old version running.

## Sizes

Measured in Docker on a PC, with Postgres:

| Size | CPU, memory | Start | Peak memory |
|---|---|---|---|
| Free | 0.25, 256 MB | 55 s | 231 MB |
| Starter | 0.5, 512 MB | 38 s | 235 MB |

- Free sleeps after 15 minutes without visitors, and API calls fail or wait while it wakes. Use it for demos.
- Memory on Free is tight. Move to Starter before giving anyone an API key.
- Keep one copy of the service: rate limits are counted per process.

## Check after the first deploy

- Countries on the admin page come from Cloudflare's `CF-IPCountry` header. If calls show no country, the header is not
  reaching the app: empty `LIMINAL_COUNTRY_HEADER`. Someone who can reach the app without passing Cloudflare can forge it.
- In the logs, each `INFO:` line starts with the visitor's address. It should be your own public address. If every visitor
  has the same one, they share one sign-in limit: `FORWARDED_ALLOW_IPS` needs the address of the proxy shown there.
