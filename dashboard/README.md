# Aria PR Reviews Dashboard

A lightweight Elm 0.19.1 + FastAPI dashboard for inspecting Aria's PR review spend, reliability, cost per PR, daily spend trends, recent reviews, and maintainer feedback dataset (`aria-pr-review-cases`) from LiteLLM Lens. A second **Todo** tab lists every pull request that was shared in Discord.

All Lens queries and dataset reads run server-side so `LENS_ADMIN_TOKEN` never reaches the browser. The bot worker's build/start commands and behavior are completely unchanged.

## Layout

- `dashboard/frontend/`: Elm 0.19.1 application (`src/Main.elm`, `elm.json`, `index.html`, `styles.css`), compiled by `dashboard/render_build.sh` to `dashboard/frontend/main.js`.
- `dashboard/server/`: FastAPI backends:
  - `app.py`: strictly admin-only dashboard web service (`aria-dashboard`).
  - `verify_app.py`: standalone public Discord OAuth2 verification web service (`aria-verify`), isolated so `aria-dashboard` is never exposed to Discord members.
  - `discord_oauth.py`, `verified_members.py`, `lens_client.py`, `auth.py`, `worker_client.py`, `requirements.txt`.
- `dashboard/tests/`: FastAPI endpoint integration tests with Lens and Discord OAuth mocked.
- `dashboard/render_build.sh`: Render build script (installs Elm 0.19.1, compiles the Elm app, installs `dashboard/server/requirements.txt`).

## Render Web Service Settings

Deploy this as a **separate Render Web Service** connected to the same repository (do not modify the existing bot worker service):

| Setting | Value |
| --- | --- |
| **Service Type** | Web Service |
| **Runtime** | Python 3 |
| **Root Directory** | *(leave blank / repo root)* |
| **Build Command** | `bash dashboard/render_build.sh` |
| **Start Command** | `uvicorn dashboard.server.app:app --host 0.0.0.0 --port $PORT` |
| **Health Check Path** | `/healthz` |

### Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `DASHBOARD_PASSWORD` | **Yes** | *(none)* | Shared dashboard password checked by the login form and HTTP Basic auth. **The server refuses to serve (HTTP 503) if unset.** |
| `LENS_ADMIN_TOKEN` | **Yes** | *(none)* | Bearer token for LiteLLM Lens (`/v1/traces/query` and `/lens/admin/datasets/...`). Never exposed to the browser. |
| `LENS_URL` | No | `https://lens-f7cz.onrender.com` | Base HTTPS URL of the LiteLLM Lens service. |
| `LENS_SERVICE_NAME` | No | `aria-litellm-discord` | `ServiceName` filter applied to `otel_traces` (falls back to `OTEL_SERVICE_NAME` if set). |
| `LENS_REVIEW_DATASET_ID` | No | `3cf7148e-1b3c-4bb5-8e76-3c1d1addbacc` | Lens dataset ID for maintainer feedback cases. |
| `LENS_REVIEW_DATASET_NAME` | No | `aria-pr-review-cases` | Fallback Lens dataset name when ID lookup returns 404. |
| `GITHUB_REPOSITORY` | No | `BerriAI/litellm` | Repository used for clickable GitHub PR links and the Todo queue. |
| `WORKER_API_URL` | No | *(none)* | Base URL of the bot's internal HTTP API over Render's private network (for example `http://lol-xxxx:10000`). When set together with `INTERNAL_API_TOKEN`, the Todo tab reads the PR queue and persists claims via this API instead of opening `DASHBOARD_DB_PATH`. |
| `INTERNAL_API_TOKEN` | No | *(none)* | Shared bearer token sent as `Authorization: Bearer <INTERNAL_API_TOKEN>` to `WORKER_API_URL`. Must match `INTERNAL_API_TOKEN` on the bot service. Never exposed to the browser. |
| `DASHBOARD_DB_PATH` | No | `ROLES_DB_PATH`, else `.data/contributor_roles.db` if that file exists | Local bot SQLite file used for dev/tests when `WORKER_API_URL` is unset. The Todo tab reads `pr_link_posters` from this database and writes pickup claims to `pr_claims`. The server does not create a database when the path is unset and the default file is missing. |
| `GITHUB_TOKEN` | No | `GITHUB_ACTOR_TOKEN` if set | Optional read-only token so Todo rows can show live title, status, author, and avatar. Without it the server uses anonymous GitHub reads, then falls back to merged-PR rows already in SQLite. At most 40 of the most recently shared PRs are fetched per load, and responses are cached for 10 minutes. |
| `DASHBOARD_SESSION_SECRET` | No | *(derived from `DASHBOARD_PASSWORD`)* | Optional separate HMAC signing key for session cookies. |
| `VERIFY_INGEST_SECRET` | No | *(none)* | Shared Bearer token required by `POST /api/internal/verified-members` for external verified-member ingestion. Returns HTTP `503` when unset. |

## Standalone Public Verification Service (`aria-verify`)

Public Discord OAuth2 member verification runs as its own **separate Render Web Service** (`aria-verify`) using `dashboard/server/verify_app.py` so the admin `aria-dashboard` URL is never exposed to Discord members. It mounts **only** `GET /auth/discord/verify`, `GET /auth/discord/callback`, and `GET /healthz`, and starts cleanly without `DASHBOARD_PASSWORD`, `LENS_ADMIN_TOKEN`, `LENS_URL`, or `DISCORD_BOT_TOKEN`.

| Setting | Value |
| --- | --- |
| **Service Type** | Web Service (`aria-verify`) |
| **Runtime** | Python 3 |
| **Root Directory** | *(leave blank / repo root)* |
| **Build Command** | `pip install -r dashboard/server/requirements.txt` |
| **Start Command** | `uvicorn dashboard.server.verify_app:app --host 0.0.0.0 --port $PORT` |
| **Health Check Path** | `/healthz` |

### `aria-verify` Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `DISCORD_CLIENT_ID` | **Yes** | *(none)* | Discord OAuth2 application client ID for public member verification (`/auth/discord/verify`). Verification stays disabled (HTTP 503) if unset. |
| `DISCORD_CLIENT_SECRET` | **Yes** | *(none)* | Discord OAuth2 application client secret. Never exposed to the browser. |
| `DISCORD_OAUTH_REDIRECT_URI` | **Yes** | *(none)* | Public callback URL registered in the Discord Developer Portal (e.g. `https://<aria-verify-host>/auth/discord/callback`). |
| `DISCORD_GUILD_ID` | **Yes** | *(none)* | Discord server (guild) ID where the `Verified` role is assigned. |
| `DISCORD_VERIFIED_ROLE_ID` | **Yes** | *(none)* | Discord role ID granted after OAuth2 email verification. |
| `DISCORD_UNVERIFIED_ROLE_ID` | No | *(none)* | Optional Discord role ID assigned on member join (by the bot worker) and removed once `Verified` is granted. Disabled when unset. |
| `WORKER_API_URL` | **Yes** *(recommended)* | *(none)* | Base URL of the bot's internal HTTP API over Render's private network (e.g. `http://lol-xxxx:10000`). Delegates verified-member persistence and role assignment to the bot worker so `aria-verify` does not need `DISCORD_BOT_TOKEN`. |
| `INTERNAL_API_TOKEN` | **Yes** *(with `WORKER_API_URL`)* | *(none)* | Shared bearer token matching `INTERNAL_API_TOKEN` on the bot worker. Never exposed to the browser. |
| `DISCORD_VERIFY_STATE_SECRET` | Recommended | *(falls back to `INTERNAL_API_TOKEN`)* | Separate HMAC signing key for OAuth CSRF `state` tokens. |
| `REQUIRE_VERIFIED_EMAIL` | No | `true` | Require `verified=true` on the Discord account's email address before granting the `Verified` role. |
| `DISCORD_INVITE_URL` | No | *(none)* | Optional HTTPS Discord invite link shown if the member completes OAuth before joining the server. |
| `DISCORD_BOT_TOKEN` | No | *(unset when `WORKER_API_URL` is set)* | Only needed for direct local SQLite mode without `WORKER_API_URL`. |

## API Endpoints

### `aria-dashboard` (`dashboard/server/app.py`, admin-only)

- `GET /healthz`: returns `200 {"status": "ok"}` when `DASHBOARD_PASSWORD` is configured, else `503`.
- `GET /api/auth/status`: returns `{"authenticated": true|false}`.
- `POST /api/auth/login`: validates `{"password": "..."}` and sets an `HttpOnly`, `SameSite=Lax` signed session cookie.
- `POST /api/auth/logout`: clears the session cookie.
- `GET /api/dashboard?start=YYYY-MM-DD&end=YYYY-MM-DD`: requires session cookie or HTTP Basic auth; defaults to UTC month-to-date. Proxies Lens ClickHouse traces and dataset stats.
- `GET /api/dataset`: requires session cookie or HTTP Basic auth; returns `aria-pr-review-cases` summary and recent cases.
- `GET /api/todo`: requires session cookie or HTTP Basic auth. Lists every PR recorded in `pr_link_posters` (live Discord messages, review-thread backfill, and `/links-backfill`). Each item includes title, number, GitHub URL, status, age, the contributor GitHub profile when it can be resolved, the stored Discord id, and who claimed it (`claimed_by` empty means unclaimed).
- `POST /api/todo/claim`: body `{"number": 123, "claimed_by": "Ishaan"}`. Records the maintainer who picked the PR up. There was no existing claim table, so this writes `pr_claims` (one row per PR; claiming again replaces the name).
- `POST /api/todo/release`: body `{"number": 123}`. Clears that claim.
- `GET /api/verified-members`: requires session cookie or HTTP Basic auth. Lists/searches verified members joined with linked GitHub handles (`?q=...&limit=...&offset=...`).
- `GET /api/verified-members.csv`: requires session cookie or HTTP Basic auth. Exports matching verified members as formula-injection-safe CSV.
- `POST /api/internal/verified-members`: requires `Authorization: Bearer <VERIFY_INGEST_SECRET>` (returns `503` when `VERIFY_INGEST_SECRET` is unset). Idempotently upserts an externally verified Discord member into `verified_members` via the worker internal API or local SQLite store.

### `aria-verify` (`dashboard/server/verify_app.py`, public OAuth only)

- `GET /healthz`: returns `200 {"status": "ok"}` (does not require `DASHBOARD_PASSWORD` or Lens env vars).
- `GET /auth/discord/verify`: public unauthenticated route that sets a signed `HttpOnly` CSRF `state` cookie and redirects to Discord OAuth2 (`identify email`). Returns a friendly disabled page when verification env vars are unset.
- `GET /auth/discord/callback`: public unauthenticated OAuth2 callback that validates `state`, exchanges `code`, fetches `/users/@me` (immediately discarding tokens), persists the member to SQLite via the worker internal API (or local store), assigns the `Verified` role, and renders an HTML confirmation page.

The dashboard password is shared, so the claim name is whatever the signed-in maintainer types. Names cannot be blank, `Unclaimed`, or contain `@everyone`, `@here`, or role mentions.

## Logo

`dashboard/frontend/logo.png` (also served as `/favicon.png`) is a trimmed, 128×128 copy of the pixel-art robot. The header mark and the login card use it with `image-rendering: pixelated`. `dashboard/frontend/train.gif` is the blue-and-white train, used as a small accent on the login card and in the Todo empty state.

## Cost Attribution Note

Total spend and the daily spend chart sum `gen_ai.cost.total_cost` across all `aria-litellm-discord` spans in the selected UTC date window. Per-review and per-PR cost columns attribute `gen_ai.cost.total_cost` wherever LLM spans share a `TraceId` with an `aria-pr-review` root span; reviews whose LLM spans sit in separate `TraceId`s display `—` for per-review cost while still being reflected in total spend and average cost per review.

## Local Development

```bash
# 1. Compile Elm frontend and install dashboard server dependencies
bash dashboard/render_build.sh

# 2. Run locally
export DASHBOARD_PASSWORD="local-dev-password"
export LENS_URL="https://lens-f7cz.onrender.com"
export LENS_ADMIN_TOKEN="your-lens-admin-token"
uvicorn dashboard.server.app:app --host 0.0.0.0 --port 8000 --reload
```

Run tests:

```bash
# Offline stdlib tests (core bot + dashboard auth/Lens aggregation)
python3 -E -s -m unittest discover -v

# FastAPI endpoint tests (requires dashboard/server/requirements.txt installed)
python3 -m unittest discover -s dashboard/tests -v
```
