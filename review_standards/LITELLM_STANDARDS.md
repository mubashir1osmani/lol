# LiteLLM Code Quality Standards

Concrete bar for pull requests to `BerriAI/litellm`. Every rule below is grounded in `BerriAI/litellm`'s actual repo files (`AGENTS.md`, `tests/unit/AGENTS.md`, `.github/CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE/general.md`, `.github/linters/ruff-strict.toml`, `.github/linters/ruff-tests.toml`, `pyproject.toml`, `litellm/scripts/check_type_discipline.py`, `litellm/scripts/check_test_quality.py`, `Makefile`).

## 0. Severity Rubric and Never-Flag List
Severity is set by the worst realistic outcome for a LiteLLM user, mapped onto `.github/PULL_REQUEST_TEMPLATE/general.md:145-167` caveat tiers (`blocker` = Severe/High, `bug` = High/Medium, `suggestion` = Medium/Low, `nit` = Low):
- **blocker** (unsafe to merge; concrete trigger AND concrete bad outcome required):
  - Secret leak or secret persisted/overwritten (key/token/credential returned by API, logged, sent to callbacks, or masked placeholder written back over the real secret on update).
  - Auth bypass or lockout (widened model/team/key access, or refusing a valid identity such as `litellm-dashboard` `UI_TEAM_ID`).
  - Data loss or corruption (spend logs, keys, budgets, DB rows, or Prisma migrations that rewrite rows per `check_migrations_no_data_rewrites.py`).
  - Breaking a public SDK or proxy contract without `!` and a `Breaking change:` line with concrete before/after evidence (`AGENTS.md:123`: name the previously valid request, config key, flag, or env var, plus before/after behavior; without evidence, it is not breaking).
  - Billing or cost miscalculation (wrong price, wrong token counts, double/skipped spend, unenforced budgets).
  - Hot-path DoS or crash at scale (unbounded CPU/memory on request parsing, or pooled/cached clients closed while long-lived holders keep using them).
  - A CI-gating lint rule whose count on a changed file actually increases from base to head (`lint_delta` head > base), or a zero-tolerance rule firing (`LIT009` `# type: ignore`, `pyproject.toml` `extend-select`).
- **bug** (wrong behavior on a reachable path, limited blast radius or workaround):
  - Error path returning raw `httpx.HTTPStatusError` or `ValueError` instead of a `BaseLLMException` subclass.
  - Breaking standalone SDK callers (code outside `litellm/proxy/` that assumes `llm_router` is non-`None` or proxy globals are initialized).
  - Direct SDK calls (`litellm.completion`, `litellm.acompletion`, `litellm.embedding`, `litellm.responses`, etc.) in proxy or router-managed paths that bypass `llm_router`, skipping retries, fallbacks, deployment routing, and proxy spend/budget enforcement.
  - Long-lived object capturing a pooled client outside the handler so it goes stale.
  - Sync vs async path mismatch (`llm_provider`, defaults, parameters).
  - Missing regression test for the bug fixed (a test that would still pass before the fix per `AGENTS.md:21-27`).
- **suggestion** (correct today, maintenance cost later):
  - New provider code not matching sibling layout (`transformation.py` subclassing `litellm/llms/base_llm/<endpoint>/transformation.py`, `handler.py`, `@client` entry point, `get_provider_*_config` registration, `HTTPHandler.post/get`, `_is_async` branch).
  - Duplicated logic next to an existing helper.
  - Hardcoded model-name checks where `model_prices_and_context_window.json` belongs.
  - Tests mocking our own internals instead of the HTTP boundary (`tests/unit/AGENTS.md`) when not already caught by CI.
- **nit** (optional, at most 1 per review, dropped if 2+ blockers exist):
  - Naming, redundant `Final`, a comment that merely restates code (`AGENTS.md:1`), or an inline import in new non-test code.

**Never flag (drop before submitting):**
1. House-rule or scope nits: `.md` file edits, unrelated file/comment headers, or minor scope nits must not count as findings or drive the verdict.
2. `[insert handwritten description here]`, an empty handwritten description section, or any line `.github/PULL_REQUEST_TEMPLATE/general.md:9-10` tells authors/agents to leave as is.
3. Anything a linter config explicitly allows: `cast(...)  # cast-ok: <reason>` (`LIT006`), `# mutable-ok:`, `# rebind-ok:`, `# guard-ok:`, `# kwargs-ok:`, `# writable-ok:`, `# comprehension-ok:`, `# frozen-ok:`, `# pyright: ignore[rule]  # reason`, or `PLC0415` inline imports (`pyproject.toml:562` lists `PLC0415` as not run in litellm CI).
4. Pre-existing lint violations whose count the PR does not increase (`lint_delta` <= 0), and code the PR did not change.
5. Style the file already uses throughout when the PR is a small fix in a legacy file (`AGENTS.md:103`). New modules do not get this pass (`AGENTS.md:10`).
6. "Missing tests" when the diff only touches tests, docs, `.github/`, or `model_prices_and_context_window*.json`, or when the mapped test file was extended.
7. Speculation with no concrete trigger (e.g. "could break callers" without naming a real caller and failure).
8. A finding another bot already raised that the head commit already fixed.
9. Rules from other repos or generic Python taste not enforced by LiteLLM.

## 1. Root-Cause Analysis First (Caller Sweep, Sibling Routes, and Bug Classes)
- **Understand the actual problem before judging code**: Read every changed production hunk (paginate truncated diffs until complete), linked GitHub issue, PR description, and surrounding code outside the diff (`find_callers`, `symbol`, `read_file`, `search_code`) to trace the real execution path in `BerriAI/litellm`.
- **Caller and sibling-route sweep**: For each changed function or handler, systematically find its callers (`find_callers` / `search_code`) and check sibling routes/handlers for parity and ordering/race interactions: streaming vs non-streaming, `streamGenerateContent` vs `generateContent`, image routes (`/images/generations`, `/images/edits`, `/images/variations`), Responses API `input`, `/v1/messages`, MCP tool results, and API-version aliases (`v1`/`v1beta`/`v1beta1`).
- **Trace callers and inverse/round-trip paths**: When a PR changes a shared helper or alters masking, redaction, serialization, encoding, or caching, trace all callers (`find_callers`) and the inverse write-back/restore/decode path on a concrete value. If a masked or transformed value gets written back over real data, that is a `blocker`.
- **Specific bug classes to check explicitly**:
  - **String booleans/numbers & mistyped config**: Values from YAML/JSON config, env vars, or request bodies arriving as `"false"`, `"0"`, or `"0.3"` where `bool(val)`, `isinstance(...)`, or silent type coercion flips or disables a check/guard.
  - **NaN / Inf / invalid numeric values**: Numeric parsing or range checks (`<`, `>`, `<=`, `>=`) on temperature, top_p, budgets, timeouts, weights, scores, or limits without finiteness checks (`math.isfinite`), since `NaN` comparisons evaluate to `False` and silently bypass bounds.
  - **Unsupported provider params & `extra_body` bypass**: Unsupported provider params forwarded raw or smuggling disallowed/unvalidated fields past allowlists or `drop_params` via `extra_body`.
- **Verdict follows findings**: Any real defect — even when phrased as a question — must produce a `needs work` verdict (never `looks good`).
- **Weigh security trade-offs**: Never recommend narrowing a security or secret-masking fix in a way that reopens a leak it closed; instead recommend fixing the broken inverse/update path so both security and round-trip correctness hold.
- **Identify the actual root cause**: Determine why the bug happens, not just what the PR author assumed. Reject symptom-level workarounds (provider `if`-branches in `litellm/main.py` or `litellm/utils.py`, `try/except` swallowing, post-hoc patching) and name the exact file and function where the real fix belongs.
- **Be constructive and concise**: Keep each inline finding to 15-25 words (`AGENTS.md:93`) combining the problem and concrete fix in plain lowercase engineering prose.

## 2. Put Code in the Right Layer and Register Providers Properly
- **OpenAI-compatible providers**: Register them in `litellm/llms/openai_like/providers.json` (loaded by `litellm/llms/openai_like/json_loader.py` and `litellm/llms/openai_like/dynamic_config.py`, plus `model_prices_and_context_window.json` as required). Do not build a custom Python provider package for a provider that is OpenAI-compatible.
- **Standalone (non-OpenAI-compatible) providers**: Put them under `litellm/llms/<provider>/<endpoint>/transformation.py` implementing the base config under `litellm/llms/base_llm/<endpoint>/` (for example `litellm/llms/base_llm/chat/transformation.py`, `litellm/llms/base_llm/batches/`, `litellm/llms/base_llm/audio_transcription/`) and verify against two siblings via `sibling_layout`.
- Never add provider-specific top-level SDK functions to `litellm/__init__.py` (for example `litellm.<provider>_batch`) when standard unified endpoints or pass-through apply.
- Do not dump provider branches, helpers, or one-off fixes into `litellm/main.py` or `litellm/utils.py`.
- Call public dispatch entry points (`litellm.completion`, `litellm.responses.dispatch.responses`, `litellm.messages.anthropic_messages`), not internal un-dispatched functions (enforced via `TID251` in `.github/linters/ruff-strict.toml`).
- Keep Rust bindings behind Python repositories in `litellm/repositories/` (`pyproject.toml` `TID251`).

## 3. Reuse Existing Helpers and HTTP Plumbing
- Check shared helpers before writing new code: `litellm/llms/<provider>/common_utils.py`, `litellm/llms/custom_httpx/http_handler.py` (`HTTPHandler`, `AsyncHTTPHandler`), `litellm/litellm_core_utils/core_helpers.py`, `litellm/litellm_core_utils/prompt_templates/factory.py`, and `litellm/litellm_core_utils/url_utils.py`.
- Route outbound requests through LiteLLM's HTTP handlers and map errors to `BaseLLMException` subclasses (`litellm/llms/base_llm/base_utils.py`) instead of calling raw `.client.send(...)` or raising raw `httpx.HTTPStatusError`/`ValueError`.
- Never capture a pooled `httpx` client in a long-lived closure or `__init__` where eviction/close can make it go stale.
- Never import private third-party internals (for example `from httpx._types import ...`).
- Do not hardcode provider base URLs or duplicate language/model normalization when the provider module already owns them (`litellm/llms/<provider>/common_utils.py`).

## 4. Model Capabilities and Pricing Belong in JSON
- Put model capabilities, context windows, supported endpoints, and pricing in `model_prices_and_context_window.json` (and `litellm/model_prices_and_context_window_backup.json` when updated together), and look them up through `litellm/litellm_core_utils/model_cost_table.py` or `litellm.get_model_info`.
- Never hardcode model allowlists, model-name prefix checks, or regex capability switches in Python code where the cost map applies.

## 5. Proxy Routes, Auth Identities, SDK Compatibility, and Hot Paths
- Put new proxy routes in dedicated modules under `litellm/proxy/` rather than bloating `litellm/proxy/proxy_server.py`.
- Define explicit FastAPI routes with typed Pydantic request/response models instead of catch-all `/{endpoint:path}` regex dispatchers with `response_model=dict[str, object]`.
- Do not modify shared core pass-through signatures (`litellm/proxy/pass_through_endpoints/pass_through_endpoints.py`) for a single niche provider unless it genuinely generalizes.
- **Auth and fallback branches**: Verify behavior for every special identity (`litellm-dashboard` `UI_TEAM_ID`, master key, JWT, no-team user, proxy-admin).
- **SDK without proxy & router bypass**: Any code reading `llm_router`, `proxy_server`, or proxy-only globals must stay safe when `llm_router is None`; breaking standalone SDK callers is a `bug` even when proxy callers still work. Conversely, proxy endpoints, middleware, and router-managed code must dispatch model calls through `llm_router` rather than calling top-level SDK functions (`litellm.completion`, `litellm.acompletion`, `litellm.embedding`, `litellm.responses`, etc.) directly — SDK calls that bypass `llm_router` skip retries, fallbacks, deployment routing, and spend/budget enforcement and are a `bug`.
- **Hot paths**: Request/response parsing, proxy request handlers, streaming iterators, middleware, cost calculation, per-call logging callbacks, and `litellm_core_utils` helpers must avoid unnecessary per-request or per-chunk O(n) work — check per-request CPU and memory cost of any new regex compile/search/scan, JSON re-parse, or full-body scan on every request/response/chunk (e.g. large escape-heavy JSON bodies). Claims that a hot-path pre-check or scan is "cheap", "linear", or "off the hot path" must be concretely justified (strictly bounded input size, fallback/error-only execution, or measured negligible cost); otherwise treat it as a performance finding (`blocker` if unbounded or severe, `bug` if a bounded regression). Do not flag one-time initialization/startup code or module-level precompiled regexes unless they actually run per request or per chunk.

## 6. Error Handling and Regression Safety
- No bare `except:` and no blind `except Exception:` that hides failures (`BLE` in `.github/linters/ruff-strict.toml`).
- No silent `try/except/pass` or `try/except/continue` (`S110`, `S112`). Catch specific exception types, log with context when recovery is intentional, and let unexpected failures surface.
- Validate inputs explicitly and fail loudly rather than silently coercing wrong types.
- **Watch for regressions**: For changes to shared paths (`litellm/main.py`, `litellm/utils.py`, `litellm/__init__.py`, `litellm/router*.py`, `litellm/litellm_core_utils/`, `litellm/llms/base_llm/`, `litellm/llms/custom_httpx/`, `litellm/proxy/auth/`, `litellm/proxy/common_utils/`, `litellm/caching/`), trace callers with `find_callers` and require regression tests for broken or altered behavior.

## 7. Grounded Typing and Lint Ratchet Gates
Enforced by `basedpyright` (`pyproject.toml` `[tool.pyright]`), `.github/linters/ruff-strict.toml`, `litellm/scripts/check_type_discipline.py`, and `litellm/scripts/type_discipline_gate.py`:
- **Ratchet rule (`AGENTS.md:67`)**: The five CI lint gates compare each rule's count against the merge-base so a rule may not grow (`lint_delta` head > base). Never flag a pre-existing count that did not increase.
- **Zero-tolerance rules**: `# type: ignore` (`LIT009`) and `pyproject.toml` `extend-select` rules are always violations on new/changed lines.
- **`typing.cast` (`LIT006`, `check_type_discipline.py:23-27`)**: A `cast` requires `# cast-ok: <reason>` on the call's first line. Flag ONLY an unsuppressed new `cast` or a `LIT006` count increase — never flag a valid `# cast-ok: <reason>`.
- **Inline imports**: `pyproject.toml:562` lists `PLC0415` as NOT run in litellm CI. Never block a PR on inline imports and never flag inline imports in `tests/`; at most note an unnecessary inline import in new non-test code as a `nit`.
- Other `LIT` rules (`LIT001` immutable annotations, `LIT003`/`LIT004` `# pyright: ignore[rule]  # reason`, `LIT007` TypeGuard/TypeIs, `LIT008` `**kwargs`, `LIT010` `: Final`, `LIT011` param rebinding, `LIT012` `ReadOnly`, `LIT014` comprehension complexity, `LIT015` frozen Pydantic models) and `Any` (`ANY_CAPS`) are valid findings ONLY when `lint_delta` increases on a changed file and no valid `*-ok: <reason>` suppression applies.
- Legacy files (`AGENTS.md:103`): a three-line fix in a legacy file must not trigger drive-by refactors.

## 8. Comments, Dead Code, and Debug Prints
- **Say no to comments in code** that merely restate what the code does (`AGENTS.md:1`); keep comments only for non-obvious invariants or required tool directives (`# pyright: ignore[rule]  # reason`, `# cast-ok: <reason>`, `# mutable-ok:`, `# noqa`, TODO/FIXME with issue link). Treat restating comments as a `nit` unless severe.
- Remove unused imports, unused variables, commented-out code, and `print()` statements (`T20`).

## 9. Focused Diffs and PR Hygiene
- One logical change per PR. Do not let minor house-rule/scope nits (such as `.md` edits or unrelated headers) drive the review verdict.
- **PR template placeholder**: `.github/PULL_REQUEST_TEMPLATE/general.md:9-10` explicitly instructs agents to leave `[insert handwritten description here]` untouched — NEVER flag it.
- **Live proof for LLM translation PRs (`AGENTS.md:49`)**: PRs changing LLM request/response/stream translation should include live-call proof in the PR body (record missing live-call or before/after proof strictly in `reviewer_notes`, never in contributor-facing `reply_text`, `findings`, or `summary`).
- **Anchoring**: PR-body, CI, Actions-approval, and bot-review findings belong strictly in `reviewer_notes` (maintainer-only), never anchored to a source file line and never posted inline to the contributor.

## 10. Tests: Unit + E2E Coverage and Third-Party Provider Proof
Enforced by `tests/unit/AGENTS.md` and `litellm/scripts/check_test_quality.py` / `litellm/scripts/test_quality_gate.py`:
- **PRs must be well tested (unit + e2e where applicable)**: Missing tests for production code changes is a finding (exempt test-only, docs, `.github/`, and cost-map JSON PRs). Include regression tests when fixing bugs or changing shared code paths.
- **New third-party providers require contributor proof**: Maintainers usually do not have credentials to test it; state plainly that we do not have credentials to test it and ask the contributor for proof (for example e2e run output).
- Place unit tests under `tests/unit/<path>` mirroring `litellm/<path>`. Extend existing test files for bug fixes. Register any new test directory in `.github/workflows/test-unit.yml`.
- Mock at the HTTP boundary (`httpx.MockTransport` or `respx`). No live network calls, no sleeping, no real clocks.
- Assert observable behavior (`TQ001` zero-assert, `TQ002` mock-echo). Never use `sys.path.insert` (`TQ003`), raw `os.environ[...] =` (`TQ004`), `litellm.<attr> =` global leaks (`TQ005`), credential-gated `pytest.skip` (`TQ006`), or un-isolated child interpreters (`TQ009`).

## 11. Security and Local Lint Gates
- Never log, return, or hardcode API keys, bearer tokens, or credentials. Never use `eval`, `exec`, or unsafe deserialization on untrusted data.
- Pass the repo checks in `Makefile` before asking for review: `make check` / `make lint` (`ruff`, `basedpyright`, `type_discipline_gate.py`, `test_quality_gate.py`, `check-circular-imports`, `check-import-safety`).
