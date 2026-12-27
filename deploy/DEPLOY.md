# Deploying the LIMINAL API on a VPS

Needs: a VPS with 2 vCPU / 2 GB RAM or more (no GPU), Docker with the compose plugin, and a domain.

1. DNS: add an A record `api.yourdomain.com` -> the VPS IP.
2. Firewall: allow only 22, 80, 443 (`ufw allow 22,80,443/tcp && ufw enable`).
3. Copy the repo to the server, **including `models/api/*.pt`** (decide, decide-2, documents, memory; they are gitignored; copy them separately, e.g. `scp`). The server checks each file against `models/api/manifest.json` at start and refuses to run on a mismatch; `curl /ready` after deploying.
4. `cp deploy/env.example deploy/.env` and fill it in on the server. Put your domain in `deploy/Caddyfile`.
5. Start: `docker compose -f deploy/docker-compose.yml up -d --build`
6. Check: `curl https://api.yourdomain.com/health`

## Customers and credits (prepaid; nobody can spend more than they paid)

    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin create-key --name acme --credit 10
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin top-up --name acme --amount 20
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin usage --name acme
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin list
    docker compose -f deploy/docker-compose.yml exec liminal python -m liminal_api.admin disable --name acme

The key is printed once; send it to the customer securely. A call the balance cannot cover gets HTTP 402
(`insufficient_quota`) before any upstream LLM call is made. Customers see their balance at `GET /v1/usage` and in
the `x-liminal-credit-remaining-usd` header of every reply.

Bring your own key: customers may send `X-Upstream-Key` (and optionally `X-Upstream-Base`, `X-Upstream-Model`) with
`liminal/documents` calls; their documents are then read on their key and only the BYOK fee is charged.

## Safety nets
- Set a credit limit on your OpenRouter key: the hard ceiling on what `liminal/documents` can ever spend.
- Back up the billing database (keys, balances, usage) regularly:
  `docker cp $(docker compose -f deploy/docker-compose.yml ps -q liminal):/app/data/liminal.db ./liminal-backup.db`
- Updates: `git pull && docker compose -f deploy/docker-compose.yml up -d --build` (the database volume is kept).

- **Agent memory** (`/v1/memory/*`) keeps its records in SQLite at `LIMINAL_MEMORY_DB`: mount it on a persistent volume (e.g. `-e LIMINAL_MEMORY_DB=/data/memory.db -v liminal-data:/data`) or records are lost when the container is replaced.
