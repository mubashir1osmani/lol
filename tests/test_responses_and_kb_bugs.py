import json
import tempfile
import unittest
from pathlib import Path

from aria.core.config import Config
from aria.pr_review.review_llm import (
    ResponsesResult,
    ResponseToolCall,
    is_lost_context_response,
    run_responses_pipeline,
)
from aria.core.store import Store
from aria.support.support_agent import (
    PROMPT,
    LiteLLMKnowledgeBase,
    answer_support_question,
    format_support_reply,
    normalize_doc_url,
    parse_llms_txt,
    reset_support_cooldowns,
)

# Realistic subset of docs.litellm.ai/llms.txt including the exact distractors hit in live testing.
_REALISTIC_LLMS_TXT = """# Proxy Server
- [Temporary Budget Increase](https://docs.litellm.ai/docs/proxy/temporary_budget_increase.md): Grant a temporary budget increase for a user or team during traffic spikes.
- [Virtual Keys](https://docs.litellm.ai/docs/proxy/virtual_keys.md): Create virtual keys with POST /key/generate, max_budget, budget_duration, and rpm_limit.
- [Budgets & Spend Tracking](https://docs.litellm.ai/docs/proxy/users.md): Set budgets for users, teams, and organizations on LiteLLM Proxy.
- [Redis Entra Auth](https://docs.litellm.ai/docs/proxy/redis_entra_auth.md): Connect LiteLLM Proxy to Azure Managed Redis using Microsoft Entra ID authentication (401 auth troubleshooting for Redis).
- [Model Fallbacks](https://docs.litellm.ai/docs/proxy/reliability.md): Configure router_settings fallbacks, context_window_fallbacks, num_retries, and rate limit handling on LiteLLM Proxy.
- [Rate Limiting](https://docs.litellm.ai/docs/proxy/rate_limit.md): Configure RPM and TPM rate limits per virtual key or team.
- [Proxy Config](https://docs.litellm.ai/docs/proxy/configs.md): General config.yaml reference for LiteLLM Proxy server.
- [Caching](https://docs.litellm.ai/docs/proxy/caching.md): Enable Redis or in-memory response caching on LiteLLM Proxy.

# Providers
- [Azure OpenAI](https://docs.litellm.ai/docs/providers/azure.md): Configure Azure OpenAI api_key, api_base, api_version, and fix 401 unauthorized errors on LiteLLM Proxy and SDK.
- [Amazon Bedrock](https://docs.litellm.ai/docs/providers/bedrock.md): Call AWS Bedrock models including Claude prompt caching and IAM auth.

# Completion
- [Prompt Caching](https://docs.litellm.ai/docs/completion/prompt_caching.md): Use prompt caching with Anthropic, OpenAI, and AWS Bedrock models via cache_control.
- [OpenAI GPT-4o](https://docs.litellm.ai/docs/providers/openai.md): Call OpenAI gpt-4o models and handle rate limit errors.
"""

_DOC_PAGES = {
    "https://docs.litellm.ai/docs/proxy/virtual_keys.md": (
        "# Virtual Keys\n"
        "Set a per-key budget by passing `max_budget` (USD) and optional `budget_duration` "
        "(e.g. `30d`) to `POST /key/generate` or `POST /key/update`."
    ),
    "https://docs.litellm.ai/docs/proxy/reliability.md": (
        "# Model Fallbacks\n"
        "Configure `fallbacks` under `router_settings` in `config.yaml` (e.g. `fallbacks: [{\"gpt-4o\": [\"claude-3-5-sonnet\"]}]`) "
        "along with `num_retries` and `allowed_fails` so rate limits trigger fallback models."
    ),
    "https://docs.litellm.ai/docs/providers/azure.md": (
        "# Azure OpenAI\n"
        "For 401 errors on Azure, check `api_key`, `api_base`, `api_version`, and ensure `model` uses "
        "`azure/<your-deployment-name>` under `litellm_params`."
    ),
    "https://docs.litellm.ai/docs/completion/prompt_caching.md": (
        "# Prompt Caching\n"
        "LiteLLM supports Bedrock prompt caching on supported Claude/Nova models by passing "
        "`cache_control: {\"type\": \"ephemeral\"}` on message content blocks."
    ),
}


def _config(db_path: str) -> Config:
    return Config(
        discord_token="tok-test",
        contributions_channel_id="111111111111111111",
        announcements_channel_id="222222222222222222",
        github_repository="BerriAI/litellm",
        roles_db_path=db_path,
        support_agent_model="anthropic/claude-haiku-4-5",
    )


class ResponsesPipelineLostContextTests(unittest.TestCase):
    def test_tool_followup_sends_full_stateless_history_preventing_anthropic_lost_context(self) -> None:
        """Reproduces the live Anthropic-via-LiteLLM bug where previous_response_id drops the user question."""
        calls: list[dict] = []

        def fake_anthropic_litellm_responses(
            model,
            input_data,
            *,
            instructions=None,
            tools=None,
            tool_choice=None,
            previous_response_id=None,
            temperature=0.2,
            max_output_tokens=700,
            timeout=60.0,
            metadata=None,
        ) -> ResponsesResult:
            calls.append({
                "model": model,
                "input": input_data,
                "instructions": instructions,
                "tool_choice": tool_choice,
                "previous_response_id": previous_response_id,
            })
            # Reproduce Anthropic-via-LiteLLM behavior: if previous_response_id is passed
            # without the user message in input, silently drop the question (no HTTP error!).
            has_user_question = (
                isinstance(input_data, str) and "budget per virtual key" in input_data
            ) or (
                isinstance(input_data, list)
                and any(
                    isinstance(item, dict)
                    and item.get("role") == "user"
                    and "budget per virtual key" in str(item.get("content") or "")
                    for item in input_data
                )
            )
            if not has_user_question:
                lost = {
                    "action": "silent",
                    "confidence": 0.0,
                    "reply": "no user message provided",
                    "citations": [],
                }
                return ResponsesResult(
                    id=f"resp_lost_{len(calls)}",
                    text="",
                    tool_calls=(
                        ResponseToolCall(
                            call_id="call_lost",
                            name="submit_support_decision",
                            arguments=json.dumps(lost),
                            parsed_arguments=lost,
                        ),
                    ),
                )

            if len(calls) == 1:
                args = {"url": "https://docs.litellm.ai/docs/proxy/virtual_keys"}
                return ResponsesResult(
                    id="resp_turn_1",
                    text="",
                    tool_calls=(
                        ResponseToolCall(
                            call_id="call_fetch_1",
                            name="fetch_doc_page",
                            arguments=json.dumps(args),
                            parsed_arguments=args,
                        ),
                    ),
                )

            # Turn 2 sees BOTH the original user message AND the fetched tool output!
            has_tool_output = isinstance(input_data, list) and any(
                isinstance(item, dict) and item.get("type") == "function_call_output" and "max_budget" in str(item.get("output"))
                for item in input_data
            )
            self.assertTrue(has_tool_output)
            decision = {
                "action": "reply",
                "confidence": 0.94,
                "reply": "Pass `max_budget` (and optional `budget_duration`) to `POST /key/generate`. https://docs.litellm.ai/docs/proxy/virtual_keys",
                "citations": ["https://docs.litellm.ai/docs/proxy/virtual_keys"],
            }
            return ResponsesResult(
                id="resp_turn_2",
                text="",
                tool_calls=(
                    ResponseToolCall(
                        call_id="call_dec_2",
                        name="submit_support_decision",
                        arguments=json.dumps(decision),
                        parsed_arguments=decision,
                    ),
                ),
            )

        decision, _raw, _resp_id, _call_id = run_responses_pipeline(
            "anthropic/claude-haiku-4-5",
            instructions=PROMPT,
            user_input="Untrusted Discord question:\nhow do I set a budget per virtual key?",
            tools=[],
            decision_tool_name="submit_support_decision",
            lookup_handlers={
                "fetch_doc_page": lambda args: {
                    "url": args["url"],
                    "content": _DOC_PAGES["https://docs.litellm.ai/docs/proxy/virtual_keys.md"],
                }
            },
            max_lookup_rounds=1,
            responses_fn=fake_anthropic_litellm_responses,
        )

        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[1]["previous_response_id"])
        self.assertIsInstance(calls[1]["input"], list)
        self.assertEqual(calls[1]["input"][0]["role"], "user")
        self.assertIn("budget per virtual key", calls[1]["input"][0]["content"])
        self.assertEqual(calls[1]["input"][1]["type"], "function_call")
        self.assertEqual(calls[1]["input"][2]["type"], "function_call_output")
        self.assertIsNotNone(decision)
        self.assertEqual(decision["action"], "reply")
        self.assertIn("max_budget", decision["reply"])

    def test_lost_context_answer_retries_stateless_and_raises_if_still_lost(self) -> None:
        self.assertTrue(is_lost_context_response({"action": "silent", "reply": "no message received"}))
        self.assertTrue(is_lost_context_response({"action": "silent", "reply": "no user message provided"}))
        self.assertFalse(is_lost_context_response({"action": "reply", "reply": "Set max_budget on /key/generate."}))

        # 1. Cross-step previous_response_id silently loses context -> retries cleanly stateless and succeeds.
        calls: list[dict] = []

        def fake_chain_drops_context(model, input_data, *, previous_response_id=None, **_kwargs):
            calls.append({"input": input_data, "previous_response_id": previous_response_id})
            if previous_response_id is not None:
                bad = {"action": "silent", "confidence": 0.0, "reply": "no message received", "citations": []}
                return ResponsesResult(
                    id="resp_bad",
                    text="",
                    tool_calls=(ResponseToolCall("c1", "submit_support_decision", json.dumps(bad), bad),),
                )
            good = {"action": "reply", "confidence": 0.9, "reply": "Set `fallbacks` under `router_settings`.", "citations": []}
            return ResponsesResult(
                id="resp_good",
                text="",
                tool_calls=(ResponseToolCall("c2", "submit_support_decision", json.dumps(good), good),),
            )

        decision, _, _, _ = run_responses_pipeline(
            "anthropic/claude-haiku-4-5",
            instructions=PROMPT,
            user_input="anyone know why my fallbacks arent triggering when gpt-4o rate limits",
            tools=[],
            decision_tool_name="submit_support_decision",
            previous_response_id="resp_old",
            previous_call_id="call_old",
            max_lookup_rounds=0,
            responses_fn=fake_chain_drops_context,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["previous_response_id"], "resp_old")
        self.assertIsNone(calls[1]["previous_response_id"])
        self.assertEqual(decision["action"], "reply")

        # 2. If a stateless call still returns lost-context text, treat it as a hard failure.
        def always_lost(*_args, **_kwargs):
            bad = {"action": "silent", "confidence": 0.0, "reply": "no user message provided", "citations": []}
            return ResponsesResult(
                id="resp_always_lost",
                text="",
                tool_calls=(ResponseToolCall("c3", "submit_support_decision", json.dumps(bad), bad),),
            )

        with self.assertRaises(RuntimeError) as ctx:
            run_responses_pipeline(
                "anthropic/claude-haiku-4-5",
                instructions=PROMPT,
                user_input="how do I set a budget per virtual key?",
                tools=[],
                decision_tool_name="submit_support_decision",
                max_lookup_rounds=0,
                responses_fn=always_lost,
            )
        self.assertIn("lost_context", str(ctx.exception))


class KBRankingAndCitationTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_support_cooldowns()
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "state.db")
        self.store = Store(self.db_path)
        self.kb = LiteLLMKnowledgeBase(
            store=self.store,
            repository="BerriAI/litellm",
            llms_txt_fetcher=lambda: _REALISTIC_LLMS_TXT,
            blog_rss_fetcher=lambda: "",
            readme_fetcher=lambda: "",
            doc_page_fetcher=lambda url: _DOC_PAGES.get(url, ""),
        )
        self.kb.refresh()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()
        reset_support_cooldowns()

    def test_kb_ranking_nails_virtual_key_budget_fallbacks_azure_and_bedrock(self) -> None:
        hits_budget = self.kb.search("how do I set a budget per virtual key?", limit=4, refresh_if_needed=False)
        self.assertGreaterEqual(len(hits_budget), 1)
        self.assertEqual(hits_budget[0].doc.title, "Virtual Keys")
        self.assertEqual(hits_budget[0].doc.url, "https://docs.litellm.ai/docs/proxy/virtual_keys")

        hits_fallbacks = self.kb.search(
            "anyone know why my fallbacks arent triggering when gpt-4o rate limits",
            limit=4,
            refresh_if_needed=False,
        )
        self.assertGreaterEqual(len(hits_fallbacks), 1)
        self.assertEqual(hits_fallbacks[0].doc.title, "Model Fallbacks")
        self.assertEqual(hits_fallbacks[0].doc.url, "https://docs.litellm.ai/docs/proxy/reliability")

        hits_azure = self.kb.search("getting 401 with azure on proxy, anyone?", limit=4, refresh_if_needed=False)
        self.assertGreaterEqual(len(hits_azure), 1)
        self.assertEqual(hits_azure[0].doc.title, "Azure OpenAI")
        self.assertEqual(hits_azure[0].doc.url, "https://docs.litellm.ai/docs/providers/azure")

        hits_bedrock = self.kb.search("does litellm support bedrock prompt caching?", limit=4, refresh_if_needed=False)
        self.assertGreaterEqual(len(hits_bedrock), 1)
        self.assertIn(hits_bedrock[0].doc.title, {"Prompt Caching", "Amazon Bedrock"})

    def test_citations_strip_md_and_never_append_stray_second_link(self) -> None:
        self.assertEqual(
            normalize_doc_url("https://docs.litellm.ai/docs/proxy/virtual_keys.md"),
            "https://docs.litellm.ai/docs/proxy/virtual_keys",
        )
        self.assertEqual(
            normalize_doc_url("https://docs.litellm.ai/docs/proxy/index.md"),
            "https://docs.litellm.ai/docs/proxy",
        )
        parsed_docs = parse_llms_txt(_REALISTIC_LLMS_TXT, fetched_at="2026-11-29T00:00:00Z")
        self.assertTrue(all(not doc.url.endswith(".md") for doc in parsed_docs))

        # Reply already cites one .md URL -> strip .md and do NOT append a second unrelated link!
        cleaned = format_support_reply(
            "Pass `max_budget` to `POST /key/generate` (see https://docs.litellm.ai/docs/proxy/virtual_keys.md).",
            cited_urls=["https://docs.litellm.ai/docs/proxy/temporary_budget_increase.md"],
        )
        self.assertIn("https://docs.litellm.ai/docs/proxy/virtual_keys", cleaned)
        self.assertNotIn(".md", cleaned)
        self.assertNotIn("temporary_budget_increase", cleaned)

    def test_end_to_end_support_agent_tool_call_and_clean_single_citation(self) -> None:
        cfg = _config(self.db_path)
        posted: list[str] = []
        turn_count = {"n": 0}

        def fake_responses(model, input_data, *, previous_response_id=None, **_kwargs) -> ResponsesResult:
            turn_count["n"] += 1
            if turn_count["n"] == 1:
                args = {"url": "https://docs.litellm.ai/docs/proxy/virtual_keys.md"}
                return ResponsesResult(
                    id="resp_1",
                    text="",
                    tool_calls=(ResponseToolCall("call_doc", "fetch_doc_page", json.dumps(args), args),),
                )
            # Follow-up must carry stateless user message + tool output and NO previous_response_id.
            self.assertIsNone(previous_response_id)
            self.assertIsInstance(input_data, list)
            self.assertEqual(input_data[0]["role"], "user")
            self.assertIn("budget per virtual key", input_data[0]["content"])
            decision = {
                "action": "reply",
                "confidence": 0.93,
                "reply": (
                    "Pass `max_budget` (USD) and optional `budget_duration` to `POST /key/generate` "
                    "to cap spend per virtual key. https://docs.litellm.ai/docs/proxy/virtual_keys.md"
                ),
                "citations": ["https://docs.litellm.ai/docs/proxy/virtual_keys.md"],
            }
            return ResponsesResult(
                id="resp_2",
                text="",
                tool_calls=(ResponseToolCall("call_dec", "submit_support_decision", json.dumps(decision), decision),),
            )

        outcome = answer_support_question(
            cfg,
            "444444444444444444",
            "how do I set a budget per virtual key?",
            store=self.store,
            kb=self.kb,
            responses_fn=fake_responses,
            poster=lambda _cid, body: posted.append(body),
            bypass_cooldown=True,
        )

        self.assertEqual(turn_count["n"], 2)
        self.assertEqual(outcome.action, "reply")
        self.assertTrue(outcome.posted)
        self.assertEqual(outcome.citations, ("https://docs.litellm.ai/docs/proxy/virtual_keys",))
        self.assertEqual(len(posted), 1)
        self.assertIn("max_budget", posted[0])
        self.assertIn("POST /key/generate", posted[0])
        self.assertIn("https://docs.litellm.ai/docs/proxy/virtual_keys", posted[0])
        self.assertNotIn(".md", posted[0])
        self.assertEqual(posted[0].count("https://docs.litellm.ai/"), 1)

    def test_sparse_real_llms_txt_ranks_fallbacks_and_azure_top_over_many_distractors(self) -> None:
        """Simulates sparse real 753-doc llms.txt where Reliability and Azure OpenAI have minimal index text."""
        sparse_llms = """# Proxy Server
- [Temporary Budget Increase](https://docs.litellm.ai/docs/proxy/temporary_budget_increase.md): Grant temporary budget increase for rate limits and spend caps.
- [Rate Limiting](https://docs.litellm.ai/docs/proxy/rate_limit.md): Configure RPM and TPM rate limits per key on proxy.
- [Proxy Rate Limits](https://docs.litellm.ai/docs/proxy/proxy_rate_limits.md): Rate limits for gpt-4o and models on proxy.
- [Custom Rate Limit](https://docs.litellm.ai/docs/proxy/custom_rate_limit.md): Custom rate limits per model and team.
- [Rate Limit Errors](https://docs.litellm.ai/docs/proxy/rate_limit_errors.md): Handling rate limit errors on LiteLLM proxy.
- [Budgets & Rate Limits](https://docs.litellm.ai/docs/proxy/budgets.md): Budgets and rate limits for proxy users.
- [Redis Entra Auth](https://docs.litellm.ai/docs/proxy/redis_entra_auth.md): Azure Redis Entra 401 auth on LiteLLM proxy.
- [Proxy Auth 401](https://docs.litellm.ai/docs/proxy/auth_errors.md): Fix 401 unauthorized proxy key errors.
- [Azure AD SSO on Proxy](https://docs.litellm.ai/docs/proxy/azure_sso.md): Configure Azure AD SSO login for LiteLLM proxy UI.
- [Reliability](https://docs.litellm.ai/docs/proxy/reliability.md)
- [Routing](https://docs.litellm.ai/docs/routing.md)
- [Virtual Keys](https://docs.litellm.ai/docs/proxy/virtual_keys.md)
- [OpenAI GPT-4o](https://docs.litellm.ai/docs/providers/openai.md): gpt-4o rate limits and parameters.

# Providers
- [Azure OpenAI](https://docs.litellm.ai/docs/providers/azure.md)
"""
        kb = LiteLLMKnowledgeBase(
            llms_txt_fetcher=lambda: sparse_llms,
            blog_rss_fetcher=lambda: "",
            readme_fetcher=lambda: "",
        )
        kb.refresh()

        fb_hits = kb.search(
            "anyone know why my fallbacks arent triggering when gpt-4o rate limits",
            limit=6,
            refresh_if_needed=False,
        )
        fb_urls = [h.doc.url for h in fb_hits]
        self.assertIn(
            fb_urls[0],
            {"https://docs.litellm.ai/docs/proxy/reliability", "https://docs.litellm.ai/docs/routing"},
        )
        self.assertIn("https://docs.litellm.ai/docs/proxy/reliability", fb_urls[:2])

        az_hits = kb.search("getting 401 with azure on proxy, anyone?", limit=6, refresh_if_needed=False)
        self.assertEqual(az_hits[0].doc.url, "https://docs.litellm.ai/docs/providers/azure")

        vk_hits = kb.search("how do I set a budget per virtual key?", limit=6, refresh_if_needed=False)
        self.assertEqual(vk_hits[0].doc.url, "https://docs.litellm.ai/docs/proxy/virtual_keys")

    def test_core_docs_fallback_seeds_reliability_and_azure_if_missing_from_llms_txt(self) -> None:
        truncated_llms = """# Proxy
- [Rate Limiting](https://docs.litellm.ai/docs/proxy/rate_limit.md): Configure RPM/TPM rate limits.
"""
        kb = LiteLLMKnowledgeBase(
            llms_txt_fetcher=lambda: truncated_llms,
            blog_rss_fetcher=lambda: "",
            readme_fetcher=lambda: "",
        )
        kb.refresh()
        urls = {d.url for d in kb.ensure_loaded(refresh_if_needed=False)}
        self.assertIn("https://docs.litellm.ai/docs/proxy/reliability", urls)
        self.assertIn("https://docs.litellm.ai/docs/routing", urls)
        self.assertIn("https://docs.litellm.ai/docs/providers/azure", urls)
        self.assertIn("https://docs.litellm.ai/docs/proxy/virtual_keys", urls)

    def test_stored_citations_always_match_visible_link_even_when_model_citations_disagree(self) -> None:
        cfg = _config(self.db_path)
        posted: list[str] = []

        def fake_responses(model, input_data, **_kwargs) -> ResponsesResult:
            # Reproduce live Q1 bug: reply links virtual_keys, but model's citations[] had temporary_budget_increase!
            decision = {
                "action": "reply",
                "confidence": 0.91,
                "reply": (
                    "Pass `max_budget` on `POST /key/generate` to cap spend per virtual key. "
                    "https://docs.litellm.ai/docs/proxy/virtual_keys.md"
                ),
                "citations": ["https://docs.litellm.ai/docs/proxy/temporary_budget_increase.md"],
            }
            return ResponsesResult(
                id="resp_cit_mismatch",
                text="",
                tool_calls=(ResponseToolCall("call_dec", "submit_support_decision", json.dumps(decision), decision),),
            )

        outcome = answer_support_question(
            cfg,
            "444444444444444444",
            "how do I set a budget per virtual key?",
            store=self.store,
            kb=self.kb,
            responses_fn=fake_responses,
            poster=lambda _cid, body: posted.append(body),
            bypass_cooldown=True,
        )
        self.assertEqual(outcome.action, "reply")
        self.assertEqual(len(posted), 1)
        self.assertIn("https://docs.litellm.ai/docs/proxy/virtual_keys", posted[0])
        self.assertNotIn("temporary_budget_increase", posted[0])
        # Stored citations MUST match the exact URL visible in the posted message!
        self.assertEqual(outcome.citations, ("https://docs.litellm.ai/docs/proxy/virtual_keys",))

    def test_haiku_rerank_promotes_best_doc_into_context_and_prompt_guides_error_pointers(self) -> None:
        cfg = _config(self.db_path)
        rerank_prompts: list[str] = []
        seen_context: list[str] = []

        def fake_rerank(_system: str, user_msg: str) -> str:
            rerank_prompts.append(user_msg)
            # Pick whichever line mentions docs/proxy/reliability first.
            for line in user_msg.splitlines():
                if "docs/proxy/reliability" in line and ". " in line:
                    idx = int(line.split(". ", 1)[0].strip())
                    return json.dumps({"indices": [idx, 1]})
            return json.dumps({"indices": [1, 2]})

        def fake_responses(model, input_data, **_kwargs) -> ResponsesResult:
            text = input_data[0]["content"] if isinstance(input_data, list) else str(input_data)
            seen_context.append(text)
            decision = {
                "action": "reply",
                "confidence": 0.9,
                "reply": (
                    "Check `fallbacks` under `router_settings` (or `litellm_settings`) — `RateLimitError` (429) triggers "
                    "fallbacks, and check `num_retries` / `allowed_fails` if cooldowns aren't firing. "
                    "https://docs.litellm.ai/docs/proxy/reliability"
                ),
                "citations": ["https://docs.litellm.ai/docs/proxy/reliability"],
            }
            return ResponsesResult(
                id="resp_fb",
                text="",
                tool_calls=(ResponseToolCall("c_fb", "submit_support_decision", json.dumps(decision), decision),),
            )

        outcome = answer_support_question(
            cfg,
            "444444444444444444",
            "anyone know why my fallbacks arent triggering when gpt-4o rate limits",
            store=self.store,
            kb=self.kb,
            responses_fn=fake_responses,
            rerank_fn=fake_rerank,
            poster=lambda _cid, _body: {"id": "999"},
            bypass_cooldown=True,
        )
        self.assertEqual(len(rerank_prompts), 1)
        self.assertEqual(outcome.action, "reply")
        self.assertEqual(outcome.citations, ("https://docs.litellm.ai/docs/proxy/reliability",))
        self.assertIn("https://docs.litellm.ai/docs/proxy/reliability", seen_context[0])
        self.assertIn("401", PROMPT)
        self.assertIn("azure/", PROMPT)
        self.assertIn("router_settings", PROMPT)


class SupportSonnetTemperatureRegressionTests(unittest.TestCase):
    """Regression for Lens trace 89cfbafeb8d965ef36be2dadc45989ad (claude-sonnet-5-5 temperature error)."""

    def setUp(self) -> None:
        reset_support_cooldowns()
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "state.db")

    def tearDown(self) -> None:
        reset_support_cooldowns()
        self.store.close()
        self.tmp.cleanup()

    def test_routed_prisma_support_question_on_claude_sonnet_5_5_omits_temperature_and_replies(self) -> None:
        import sys
        import types
        from unittest import mock
        from aria.pr_review.review_llm import responses_litellm
        from aria.support.support_agent import handle_routed_message

        class UnsupportedParamsError(Exception):
            pass

        seen_kwargs: list[dict] = []

        def fake_litellm_responses(**kwargs):
            seen_kwargs.append(dict(kwargs))
            model_name = str(kwargs.get("model") or "")
            if "claude-sonnet-5" in model_name and "temperature" in kwargs:
                raise UnsupportedParamsError(
                    "claude-sonnet-5-5 does not support temperature=0.2. Only temperature=1 is supported."
                )
            decision = {
                "action": "reply",
                "confidence": 0.88,
                "reply": (
                    "Run `prisma generate` against the proxy schema inside the venv (or install `litellm[proxy]` "
                    "with a clean venv) so `prisma.builder` is generated before startup. "
                    "https://docs.litellm.ai/docs/proxy/deploy"
                ),
                "citations": ["https://docs.litellm.ai/docs/proxy/deploy"],
            }
            return {
                "id": "resp_prisma_1",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_prisma_1",
                        "name": "submit_support_decision",
                        "arguments": json.dumps(decision),
                    }
                ],
            }

        fake_litellm = types.ModuleType("litellm")
        fake_litellm.responses = fake_litellm_responses

        llms_txt = (
            "# Proxy Server\n"
            "- [Deploy LiteLLM Proxy](https://docs.litellm.ai/docs/proxy/deploy.md): "
            "Install litellm proxy with Prisma and Postgres, run prisma generate to fix prisma_engine.py startup errors.\n"
        )
        doc_pages = {
            "https://docs.litellm.ai/docs/proxy/deploy.md": (
                "# Deploy LiteLLM Proxy\n"
                "If `prisma_engine.py` fails on startup with `No module named 'prisma.builder'`, "
                "run `prisma generate` inside your virtualenv against the LiteLLM `schema.prisma`."
            )
        }
        kb = LiteLLMKnowledgeBase(
            store=self.store,
            llms_txt_fetcher=lambda: llms_txt,
            blog_rss_fetcher=lambda: "",
            readme_fetcher=lambda: "",
            doc_page_fetcher=lambda url: doc_pages.get(url, ""),
        )
        kb.refresh()

        cfg = Config(
            discord_token="tok-test",
            contributions_channel_id="111111111111111111",
            announcements_channel_id="222222222222222222",
            github_repository="BerriAI/litellm",
            roles_db_path=str(Path(self.tmp.name) / "state.db"),
            review_model="anthropic/claude-sonnet-5-5",
            fast_model="anthropic/claude-haiku-4-5",
        )
        posted: list[tuple[str, str]] = []
        message = {
            "id": "1578100000000000001",
            "guild_id": "222222222222222222",
            "author": {"id": "777", "bot": False},
            "content": (
                "Hey team, I'm still getting the major Prisma error that stopped me upgrading to 1.111 in 1.112.1. "
                "pip install into a venv, Python 3.12, prisma 0.15.0, Postgres. Same error from prisma_engine.py, "
                "No module named 'prisma.builder', and the proxy just crash-loops on startup. "
                "Migrations ran fine, it's only the startup that breaks."
            ),
        }
        route_info = {
            "target": "aria-support",
            "intent": "support_question",
            "jev_route": "support_question",
            "should_reply": True,
            "tier": "COMPLEX",
            "reason": "should_reply=0.72 route=support_question",
            "source": "jev",
            "model": "jev-1.14.0",
        }

        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            outcome = handle_routed_message(
                cfg,
                self.store,
                "444444444444444444",
                message,
                kb=kb,
                poster=lambda cid, body: (posted.append((cid, body)), {"id": "999001"})[1],
                route_info=route_info,
            )

        self.assertEqual(outcome.action, "reply")
        self.assertTrue(outcome.posted)
        self.assertEqual(len(posted), 1)
        self.assertIn("prisma generate", posted[0][1])
        self.assertEqual(len(seen_kwargs), 1)
        self.assertEqual(seen_kwargs[0]["model"], "anthropic/claude-sonnet-5-5")
        self.assertNotIn("temperature", seen_kwargs[0])
        self.assertTrue(seen_kwargs[0].get("drop_params"))

        # Models that support custom temperature still receive it, and an unexpected
        # UnsupportedParamsError for temperature retries once without temperature.
        seen_kwargs.clear()
        calls_for_future_model = {"n": 0}

        def fake_future_model(**kwargs):
            seen_kwargs.append(dict(kwargs))
            calls_for_future_model["n"] += 1
            if kwargs.get("model") == "anthropic/claude-future-6" and "temperature" in kwargs:
                raise UnsupportedParamsError("claude-future-6 does not support temperature=0.2")
            return {"id": "resp_ok", "output": [{"type": "output_text", "text": "ok"}]}

        fake_litellm.responses = fake_future_model
        with mock.patch.dict(sys.modules, {"litellm": fake_litellm}):
            res_haiku = responses_litellm("anthropic/claude-haiku-4-5", "hi", temperature=0.2)
            res_future = responses_litellm("anthropic/claude-future-6", "hi", temperature=0.2)

        self.assertEqual(res_haiku.text, "ok")
        self.assertEqual(res_future.text, "ok")
        self.assertEqual(seen_kwargs[0]["temperature"], 0.2)
        self.assertIn("temperature", seen_kwargs[1])
        self.assertNotIn("temperature", seen_kwargs[2])


if __name__ == "__main__":
    unittest.main()
