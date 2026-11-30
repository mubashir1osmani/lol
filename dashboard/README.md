# Aria PR Reviews Dashboard

A lightweight Elm 0.19.1 + FastAPI dashboard for inspecting Aria's PR review spend, reliability, cost per PR, daily spend trends, recent reviews, and maintainer feedback dataset (`aria-pr-review-cases`) from LiteLLM Lens.

All Lens queries and dataset reads run server-side so `LENS_ADMIN_TOKEN` never reaches the browser. The bot worker's build/start commands and behavior are completely unchanged.

## Layout

- `dashboard/frontend/`: Elm 0.19.1 application (`src/Main.elm`, `elm.json`, `index.html`, `styles.css`), compiled by `dashboard/render_build.sh` to `dashboard/frontend/main.js`.
- `dashboard/server/`: FastAPI backend (`app.py`, `lens_client.py`, `auth.py`, `requirements.txt`).
- `dashboard/tests/`: FastAPI endpoint integration tests with Lens mocked.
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
| `GITHUB_REPOSITORY` | No | `BerriAI/litellm` | Repository used for clickable GitHub PR links. |
| `DASHBOARD_SESSION_SECRET` | No | *(derived from `DASHBOARD_PASSWORD`)* | Optional separate HMAC signing key for session cookies. |

## API Endpoints

- `GET /healthz`: returns `200 {"status": "ok"}` when `DASHBOARD_PASSWORD` is configured, else `503`.
- `GET /api/auth/status`: returns `{"authenticated": true|false}`.
- `POST /api/auth/login`: validates `{"password": "..."}` and sets an `HttpOnly`, `SameSite=Lax` signed session cookie.
- `POST /api/auth/logout`: clears the session cookie.
- `GET /api/dashboard?start=YYYY-MM-DD&end=YYYY-MM-DD`: requires session cookie or HTTP Basic auth; defaults to UTC month-to-date. Proxies Lens ClickHouse traces and dataset stats.
- `GET /api/dataset`: requires session cookie or HTTP Basic auth; returns `aria-pr-review-cases` summary and recent cases.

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
