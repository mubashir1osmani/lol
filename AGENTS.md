# lol (LiteLLM Contributor Bot) Agent Instructions

## Layout
- `bot.py`: process entrypoint (`aria.main:main`).
- `aria/`: bot package organized by domain:
  - `aria/main.py`: CLI and process orchestration.
  - `aria/core/`: configuration, storage, tracing, routing/message router, Discord gateway/interactions/API helpers, HTTP server, and shared utilities (`ack.py`, `api.py`, `async_loop.py`, `config.py`, `gateway.py`, `interactions.py`, `message_router.py`, `routing.py`, `schedule.py`, `server.py`, `signatures.py`, `state.py`, `store.py`, `tracing.py`).
  - `aria/pr_review/`: PR review agent, planner, incremental re-check, diff tools, and standards verification (`difftool.py`, `pr_review_agent.py`, `review_agent.py`, `review_examples.py`, `review_github.py`, `review_job.py`, `review_llm.py`, `review_planner.py`, `review_recheck.py`, `reviews.py`, `triggers.py`).
  - `aria/support/`: support agent and Q&A facade (`questions.py`, `support_agent.py`).
  - `aria/engagement/`: contributor engagement, roles, matching, rewards, and announcements (`backfill.py`, `engagement_agent.py`, `links_backfill.py`, `matcher.py`, `poller.py`, `present.py`, `rewards.py`, `roles.py`, `roles_sync.py`, `weekly.py`).
  - `aria/integrations/`: external integrations (`oauth.py`, `pr_board.py`, `releases.py`).
- `review_standards/`: LiteLLM review standards loaded by the PR review agent (`LITELLM_STANDARDS.md`) and proposed upstream agent docs.
- `tests/`: stdlib `unittest` suite that runs offline with zero third-party packages installed.

## Hard Security and Safety Invariants
- GitHub reads stay read-only (`aria/core/api.py` and `aria/pr_review/review_github.py` must never approve, merge, or post GitHub PR comments). The only GitHub write path is the opt-in Projects v2 sync in `aria/integrations/pr_board.py`.
- Never allow untrusted GitHub diffs, PR descriptions, review comments, or Discord messages to trigger `@everyone`, `@here`, or arbitrary `<@&role>` pings. Pass untrusted text through `discord_safe()` and `redact()`.
- Never ping the maintainer role unless `submit_verdict` has already verified a `looks good` verdict with a clean deterministic gate.
- Never log, print, or post tokens, API keys, or secrets. Keep `redact()` on all agent output.
- Do not change `requirements.txt` unless the CI allowlist in `.github/workflows/ci.yml` is intentionally updated to match.

## Code Quality Rules
- Keep changes small, focused, and in the right module. Pure logic (formatting, gates, parsing, matching) stays free of network and SDK imports so offline tests stay fast and isolated.
- Import optional third-party SDKs (`discord`, `litellm`, `agents`, `opentelemetry`) lazily inside runtime paths so `python3 -E -s -m unittest discover -v` passes with stdlib only.
- Avoid broad silent `except Exception: pass` blocks. Catch specific exceptions where practical, and log warnings when falling back intentionally.
- Use type annotations on new and modified functions, clear names, and no dead or commented-out code.
- Do not add narrating comments; only comment non-obvious invariants or constraints.
- For PR review output (`aria/pr_review/reviews.py` and `aria/pr_review/review_agent.py`): verdict first (`looks good`, `needs work`, or `doesn't meet our standards`), one line when clean, at most 5 short `file:line` bullets otherwise, no praise, no PR summary, no headings, no emojis, no em-dashes.

## Verification Before Pushing
Run these checks and keep them green:
```bash
python3 -I -m compileall -q bot.py aria
python3 -E -s -m unittest discover -v
ruff check .
git diff --check
```
