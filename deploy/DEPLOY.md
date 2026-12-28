# Deploying the LIMINAL API on a VPS

For Naija Cloud (no server to manage), see `deploy/NAIJACLOUD.md`.

Needs: a VPS with 2 vCPU / 2 GB RAM or more (no GPU), Docker with the compose plugin, and a domain.

1. DNS: add an A record `api.yourdomain.com` -> the VPS IP.
2. Firewall: allow only 22, 80, 443 (`ufw allow 22,80,443/tcp && ufw enable`).
3. Copy the repo to the server, **including `models/api/*.pt`** (decide, decide-2, documents, memory; they are gitignored; copy them separately, e.g. `scp`). The server checks each file against `models/api/manifest.json` at start and refuses to run on a mismatch; `curl /ready` after deploying.
4. Create a Postgres database at your provider, in the server's region and with automatic backups.
   `cp deploy/env.example deploy/.env` and fill it in on the server, with the database's URL as `DATABASE_URL`. Put your domain in `deploy/Caddyfile`.
5. Start: `docker compose -f deploy/docker-compose.yml up -d --build`
6. Check: `curl https://api.yourdomain.com/health`

## Admin page

Set `LIMINAL_ADMIN_EMAIL` and a temporary `LIMINAL_ADMIN_PASSWORD` in `deploy/.env` before the first start, sign in at
`https://api.yourdomain.com/login`, and choose your own password when asked. Then clear `LIMINAL_ADMIN_PASSWORD`. The page
at `/admin` does what the commands below do: memory limits and prices, keys, accounts, and a log of every change.

- Only `LIMINAL_ADMIN_EMAIL` decides who is an admin. After changing it, run `docker compose -f deploy/docker-compose.yml up -d`.
- The server does not start if a listed email has no account and `LIMINAL_ADMIN_PASSWORD` is empty.
- If a listed email already had an account, it keeps its password and the server logs `admin_promoted`. Emails are not
  verified, so make sure that account is yours; if not, reset its password with `set-password`.
- Lost admin password: `set-password --email E` on the server.

## Customers and credits (prepaid; nobody can spend more than they paid)

    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin create-key --name acme --credit 10
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin top-up --name acme --amount 20
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin usage --name acme
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin list
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin disable --name acme

Memory limits and prices, changed without a restart (leave out `--name` to change them for every key):

    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin settings --name acme
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin set memory-cap 50000 --name acme
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin set memory-billing off --name acme

Web-app accounts (one balance for all of an account's keys): `create-account --email E --credit 10`,
`top-up-account --email E --amount 20`, `set-password --email E`, `accounts`, run the same way.

The key is printed once; send it to the customer securely. A call the balance cannot cover gets HTTP 402
(`insufficient_quota`) before any upstream LLM call is made. Customers see their balance at `GET /v1/usage` and in
the `x-liminal-credit-remaining-usd` header of every reply.

Bring your own key: customers may send `X-Upstream-Key` (and optionally `X-Upstream-Base`, `X-Upstream-Model`) with
`liminal/documents` calls; their documents are then read on their key and only the BYOK fee is charged.

## Safety nets
- Set a credit limit on your OpenRouter key: the hard ceiling on what `liminal/documents` can ever spend.
- With Postgres, turn on your provider's automatic backups. For a copy of your own (`pg_dump` must be at least the server's
  version), run this on the server, so the URL stays there:
  `pg_dump "$(docker compose -f deploy/docker-compose.yml exec -T liminal printenv DATABASE_URL)" -Fc -f liminal-backup.dump`
- Without `DATABASE_URL`, back up the SQLite billing database (keys, balances, usage) regularly:
  `docker cp $(docker compose -f deploy/docker-compose.yml ps -q liminal):/app/data/liminal.db ./liminal-backup.db`
- Updates: `git pull && docker compose -f deploy/docker-compose.yml up -d --build` (the database volume is kept).

- **Agent memory** (`/v1/memory/*`) is in Postgres with the rest. Without `DATABASE_URL` it keeps its records in SQLite at `LIMINAL_MEMORY_DB`: `docker-compose.yml` puts it on the saved volume (`/app/data/memory.db`). Without compose, mount it on a persistent volume yourself, or records are lost when the container is replaced. Back it up like the billing database.
