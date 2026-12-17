"""Regression tests for Aria support incident fixes, read-only codebase tools, and GraphQL crawl."""

from __future__ import annotations

import base64
import io
import json
import logging
import tempfile
import unittest
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request
from unittest import mock

from aria.core import api
from aria.core.config import Config
from aria.core.routing import is_always_thinking_model
from aria.core.store import Store
from aria.engagement.github_crawl import (
    _BACKFILL_ISSUES_QUERY,
    _BACKFILL_PRS_QUERY,
    run_github_history_backfill,
    run_github_incremental_sync,
)
from aria.pr_review.review_llm import (
    ResponseToolCall,
    ResponsesResult,
    run_responses_pipeline,
)
from aria.support import support_agent
from aria.support.support_agent import (
    KBDocument,
    LiteLLMKnowledgeBase,
    answer_support_question,
    read_repo_file,
    reset_support_cooldowns,
    search_github_issues,
    search_repo_code,
)


def _make_config(**overrides) -> Config:
    base = {
        "discord_token": "secret-discord-token",
        "discord_public_key": "",
        "discord_guild_id": "123",
        "contributions_channel_id": "456",
        "announcements_channel_id": "789",
        "github_repository": "BerriAI/litellm",
        "github_token": "ghp_test_token",
        "review_model": "anthropic/claude-sonnet-5-5",
        "fast_model": "anthropic/claude-haiku-4-5",
        "support_repro_enabled": False,
    }
    base.update(overrides)
    return Config(**base)


def _make_kb(tmp_dir: str) -> LiteLLMKnowledgeBase:
    doc_pages = {
        "https://docs.litellm.ai/docs/proxy/deploy.md": (
            "Deploy LiteLLM Proxy using Helm chart deploy/charts/litellm-helm."
        ),
        "https://docs.litellm.ai/docs/proxy/deploy": (
            "Deploy LiteLLM Proxy using Helm chart deploy/charts/litellm-helm."
        ),
    }
    kb = LiteLLMKnowledgeBase(
        cache_path=f"{tmp_dir}/kb.json",
        doc_page_fetcher=lambda url: doc_pages.get(url, ""),
    )
    kb._docs = [
        KBDocument(
            doc_id="doc_deploy",
            url="https://docs.litellm.ai/docs/proxy/deploy",
            title="Deploying LiteLLM Proxy (Helm & Kubernetes)",
            source="docs_index",
            content=(
                "Deploy LiteLLM Proxy on Kubernetes using the Helm chart under "
                "deploy/charts/litellm-helm with values.yaml and ingress settings."
            ),
            fetched_at="2026-12-17T00:00:00Z",
        ),
        KBDocument(
            doc_id="doc_vkeys",
            url="https://docs.litellm.ai/docs/proxy/virtual_keys",
            title="Virtual Keys",
            source="docs_index",
            content="Create virtual keys via POST /key/generate with max_budget.",
            fetched_at="2026-12-17T00:00:00Z",
        ),
        KBDocument(
            doc_id="doc_rel",
            url="https://docs.litellm.ai/docs/proxy/reliability",
            title="Reliability - Retries & Fallbacks",
            source="docs_index",
            content="Configure fallbacks and num_retries in router_settings.",
            fetched_at="2026-12-17T00:00:00Z",
        ),
    ]
    kb._loaded = True
    return kb


def _mock_http_response(payload: object, status: int = 200) -> mock.MagicMock:
    resp = mock.MagicMock()
    resp.__enter__.return_value = resp
    resp.status = status
    resp.headers = {}
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    return resp


class SupportDecisionCoercionAndNudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_support_cooldowns()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kb = _make_kb(self.tmp.name)

    def test_flag_maintainer_tool_call_with_empty_args_posts_flag_maintainer(self) -> None:
        """Repro of message 1582969631210086541: Sonnet 5.5 calls `flag_maintainer` with empty args."""
        cfg = _make_config(review_model="anthropic/claude-sonnet-5-5")
        calls: list[dict] = []
        posted: list[tuple[str, str]] = []

        def fake_responses(model, input_data, **kwargs):
            calls.append({"model": model, "input": input_data, "tool_choice": kwargs.get("tool_choice"), "tools": kwargs.get("tools")})
            if len(calls) == 1:
                return ResponsesResult(
                    id="resp_1",
                    text="",
                    tool_calls=(
                        ResponseToolCall(
                            call_id="call_doc_1",
                            name="fetch_doc_page",
                            arguments=json.dumps({"url": "https://docs.litellm.ai/docs/proxy/deploy"}),
                            parsed_arguments={"url": "https://docs.litellm.ai/docs/proxy/deploy"},
                        ),
                    ),
                )
            return ResponsesResult(
                id="resp_2",
                text="",
                tool_calls=(
                    ResponseToolCall(
                        call_id="call_flag_1",
                        name="flag_maintainer",
                        arguments="",
                        parsed_arguments=None,
                    ),
                ),
            )

        outcome = answer_support_question(
            cfg,
            "111222333",
            "How do I configure multi-host ingress in the LiteLLM helm chart?",
            kb=self.kb,
            responses_fn=fake_responses,
            poster=lambda ch, body: (posted.append((ch, body)) or {"id": "msg_flag_1"}),
            bypass_cooldown=True,
            route_info={"should_reply": True, "intent": "support_question", "reason": "should_reply=0.96 route=support_question"},
        )

        self.assertEqual(outcome.action, "flag_maintainer")
        self.assertTrue(outcome.posted)
        self.assertEqual(outcome.posted_message_id, "msg_flag_1")
        self.assertEqual(len(posted), 1)
        self.assertIn("flag a maintainer", posted[0][1].lower())
        # Sonnet 5.5 must never receive forced tool_choice.
        for call in calls:
            self.assertEqual(call["tool_choice"], "auto")

    def test_reply_and_silent_action_enum_tool_calls_are_coerced(self) -> None:
        decision_tool = {
            "type": "function",
            "name": "submit_support_decision",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["reply", "flag_maintainer", "silent"]},
                    "confidence": {"type": "number"},
                    "reply": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
            },
        }

        def fake_reply(*_args, **_kwargs):
            return ResponsesResult(
                id="r_reply",
                text="",
                tool_calls=(
                    ResponseToolCall(
                        call_id="c_reply",
                        name="reply",
                        arguments=json.dumps({"reply": "Configure ingress.hosts in values.yaml."}),
                        parsed_arguments={"reply": "Configure ingress.hosts in values.yaml."},
                    ),
                ),
            )

        dec, _raw, _rid, cid = run_responses_pipeline(
            "anthropic/claude-sonnet-5-5",
            instructions="sys",
            user_input="helm ingress?",
            tools=[decision_tool],
            decision_tool_name="submit_support_decision",
            max_lookup_rounds=0,
            responses_fn=fake_reply,
        )
        self.assertIsNotNone(dec)
        self.assertEqual(dec["action"], "reply")
        self.assertEqual(dec["reply"], "Configure ingress.hosts in values.yaml.")
        self.assertGreaterEqual(dec["confidence"], 0.65)
        self.assertEqual(cid, "c_reply")

        def fake_silent(*_args, **_kwargs):
            return ResponsesResult(
                id="r_silent",
                text="",
                tool_calls=(ResponseToolCall("c_silent", "silent", "{}", {}),),
            )

        dec_s, *_ = run_responses_pipeline(
            "anthropic/claude-sonnet-5-5",
            instructions="sys",
            user_input="chatter",
            tools=[decision_tool],
            decision_tool_name="submit_support_decision",
            max_lookup_rounds=0,
            responses_fn=fake_silent,
        )
        self.assertEqual(dec_s["action"], "silent")

    def test_always_thinking_model_retries_once_with_nudge_after_lookups(self) -> None:
        self.assertTrue(is_always_thinking_model("anthropic/claude-sonnet-5-5"))
        self.assertTrue(is_always_thinking_model("anthropic/claude-opus-5-5"))
        self.assertFalse(is_always_thinking_model("anthropic/claude-sonnet-4-5"))
        self.assertFalse(is_always_thinking_model("anthropic/claude-haiku-4-5"))

        decision_tool = {
            "type": "function",
            "name": "submit_support_decision",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["reply", "flag_maintainer", "silent"]},
                },
            },
        }
        lookup_tool = {
            "type": "function",
            "name": "fetch_doc_page",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
        }
        calls: list[dict] = []

        def fake_responses(model, input_data, **kwargs):
            calls.append({
                "model": model,
                "input": input_data,
                "tool_choice": kwargs.get("tool_choice"),
                "tools": kwargs.get("tools"),
            })
            if len(calls) == 1:
                return ResponsesResult(
                    id="r1",
                    text="",
                    tool_calls=(
                        ResponseToolCall("call_1", "fetch_doc_page", '{"url": "https://docs.litellm.ai/docs/proxy/deploy"}', {"url": "https://docs.litellm.ai/docs/proxy/deploy"}),
                    ),
                )
            if len(calls) == 2:
                # Final turn fails to call decision tool (returns empty text + unexecuted lookup).
                return ResponsesResult(
                    id="r2",
                    text="",
                    tool_calls=(
                        ResponseToolCall("call_extra", "fetch_doc_page", '{"url": "https://docs.litellm.ai/docs/proxy/deploy"}', {"url": "https://docs.litellm.ai/docs/proxy/deploy"}),
                    ),
                )
            # Nudge retry returns valid decision.
            dec = {"action": "reply", "confidence": 0.9, "reply": "Use ingress.hosts in values.yaml.", "citations": []}
            return ResponsesResult(
                id="r3",
                text="",
                tool_calls=(ResponseToolCall("call_dec", "submit_support_decision", json.dumps(dec), dec),),
            )

        dec, _raw, _rid, _cid = run_responses_pipeline(
            "anthropic/claude-opus-5-5",
            instructions="sys",
            user_input="helm ingress?",
            tools=[lookup_tool, decision_tool],
            decision_tool_name="submit_support_decision",
            lookup_handlers={"fetch_doc_page": lambda _a: {"content": "helm doc"}},
            max_lookup_rounds=1,
            responses_fn=fake_responses,
        )

        self.assertEqual(len(calls), 3)
        self.assertEqual([c["tool_choice"] for c in calls], ["auto", "auto", "auto"])
        # Final turn and nudge turn only expose submit_support_decision.
        self.assertEqual([t["name"] for t in calls[1]["tools"]], ["submit_support_decision"])
        self.assertEqual([t["name"] for t in calls[2]["tools"]], ["submit_support_decision"])
        # Nudge turn appends function_call_output and user nudge referencing submit_support_decision.
        nudge_input = calls[2]["input"]
        self.assertTrue(
            any(
                isinstance(item, dict)
                and item.get("type") == "function_call_output"
                and item.get("call_id") == "call_extra"
                and "submit_support_decision" in str(item.get("output"))
                for item in nudge_input
            )
        )
        self.assertTrue(
            any(
                isinstance(item, dict)
                and item.get("role") == "user"
                and "submit_support_decision" in str(item.get("content"))
                for item in nudge_input
            )
        )
        self.assertEqual(dec["action"], "reply")

    def test_no_decision_empty_text_flags_maintainer_instead_of_silent(self) -> None:
        cfg = _make_config(review_model="anthropic/claude-sonnet-5-5")
        calls = 0
        posted: list[tuple[str, str]] = []

        def always_empty(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            return ResponsesResult(id=f"r_empty_{calls}", text="", tool_calls=())

        outcome = answer_support_question(
            cfg,
            "999888777",
            "How do I configure multi-host ingress in LiteLLM helm chart?",
            kb=self.kb,
            responses_fn=always_empty,
            poster=lambda ch, body: (posted.append((ch, body)) or {"id": "msg_fallback_1"}),
            bypass_cooldown=True,
            route_info={"should_reply": True, "intent": "support_question", "reason": "should_reply=0.95 route=support_question"},
        )

        # Should have attempted initial call + 1 nudge retry, then flagged maintainer (never silent).
        self.assertEqual(calls, 2)
        self.assertEqual(outcome.action, "flag_maintainer")
        self.assertTrue(outcome.posted)
        self.assertEqual(len(posted), 1)
        self.assertIn("flag a maintainer", posted[0][1].lower())

    def test_explicit_silent_decision_remains_silent(self) -> None:
        cfg = _make_config(review_model="anthropic/claude-sonnet-5-5")
        posted: list[tuple[str, str]] = []

        def explicit_silent(*_args, **_kwargs):
            dec = {"action": "silent", "confidence": 0.9, "reply": "", "citations": []}
            return ResponsesResult(
                id="r_sil",
                text="",
                tool_calls=(ResponseToolCall("c_sil", "submit_support_decision", json.dumps(dec), dec),),
            )

        outcome = answer_support_question(
            cfg,
            "999888776",
            "How do I configure multi-host ingress in LiteLLM helm chart?",
            kb=self.kb,
            responses_fn=explicit_silent,
            poster=lambda ch, body: (posted.append((ch, body)) or {"id": "msg_nope"}),
            bypass_cooldown=True,
            route_info={"should_reply": True, "intent": "support_question"},
        )
        self.assertEqual(outcome.action, "silent")
        self.assertFalse(outcome.posted)
        self.assertEqual(posted, [])


class SupportCodebaseToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_support_cooldowns()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kb = _make_kb(self.tmp.name)

    def test_search_code_and_read_repo_file_validate_and_fetch_via_mock_http(self) -> None:
        seen_urls: list[str] = []
        ingress_yaml = (
            "{{- if .Values.ingress.enabled -}}\n"
            "{{- range .Values.ingress.hosts }}\n"
            "- host: {{ .host | quote }}\n"
            "{{- end }}\n"
            "@everyone sk-secret123456789012345678901234\n"
        )
        encoded_yaml = base64.b64encode(ingress_yaml.encode("utf-8")).decode("ascii")

        def fake_open(req: Request, timeout=None):
            seen_urls.append(req.full_url)
            if "/search/code?" in req.full_url:
                return _mock_http_response({
                    "items": [
                        {
                            "name": "ingress.yaml",
                            "path": "deploy/charts/litellm-helm/templates/ingress.yaml",
                            "repository": {"full_name": "BerriAI/litellm"},
                        },
                        {
                            "name": "evil.yaml",
                            "path": "other/file.yaml",
                            "repository": {"full_name": "evil/repo"},
                        },
                    ]
                })
            if req.full_url.endswith("/contents/deploy/charts/litellm-helm?ref=main"):
                return _mock_http_response([
                    {"name": "values.yaml", "path": "deploy/charts/litellm-helm/values.yaml", "type": "file", "size": 512},
                    {"name": "templates", "path": "deploy/charts/litellm-helm/templates", "type": "dir", "size": 0},
                ])
            if req.full_url.endswith("/contents/deploy/charts/litellm-helm/templates/ingress.yaml?ref=main"):
                return _mock_http_response({
                    "type": "file",
                    "encoding": "base64",
                    "size": len(ingress_yaml),
                    "content": encoded_yaml,
                })
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with mock.patch.object(api, "_open_request", side_effect=fake_open):
            search_res = search_repo_code(
                "repo:evil/other ingress hosts",
                path="deploy/charts/litellm-helm",
                token="ghp_test",
                limit=5,
            )
            dir_res = read_repo_file("deploy/charts/litellm-helm", token="ghp_test")
            file_res = read_repo_file(
                "deploy/charts/litellm-helm/templates/ingress.yaml",
                token="ghp_test",
                max_chars=250,
            )

        self.assertTrue(search_res["available"])
        self.assertEqual(search_res["count"], 1)
        self.assertEqual(search_res["hits"][0]["path"], "deploy/charts/litellm-helm/templates/ingress.yaml")
        self.assertEqual(
            search_res["hits"][0]["url"],
            "https://github.com/BerriAI/litellm/blob/main/deploy/charts/litellm-helm/templates/ingress.yaml",
        )
        # Stripped evil repo qualifier and forced BerriAI/litellm.
        self.assertIn("repo%3ABerriAI%2Flitellm", seen_urls[0])
        self.assertNotIn("evil", seen_urls[0])

        self.assertEqual(dir_res["type"], "dir")
        self.assertEqual(len(dir_res["entries"]), 2)
        self.assertEqual(dir_res["url"], "https://github.com/BerriAI/litellm/tree/main/deploy/charts/litellm-helm")

        self.assertEqual(file_res["type"], "file")
        self.assertIn(".Values.ingress.hosts", file_res["content"])
        self.assertNotIn("@everyone", file_res["content"])
        self.assertNotIn("sk-secret123456789012345678901234", file_res["content"])

    def test_code_tools_reject_other_repos_and_path_traversal(self) -> None:
        with mock.patch.object(api, "_open_request") as open_req:
            r1 = search_repo_code("ingress", repository="other/repo", token="ghp_test")
            r2 = read_repo_file("values.yaml", repository="other/repo", token="ghp_test")
            r3 = read_repo_file("../secrets.yaml", token="ghp_test")
            r4 = read_repo_file("deploy/../../etc/passwd", token="ghp_test")
            r5 = read_repo_file("deploy/charts?ref=evil", token="ghp_test")
            r6 = read_repo_file("", token="ghp_test")
        open_req.assert_not_called()
        self.assertEqual(r1["error"], "repository_not_allowed")
        self.assertEqual(r2["error"], "repository_not_allowed")
        for res in (r3, r4, r5, r6):
            self.assertEqual(res["error"], "invalid_path")

    def test_read_repo_file_falls_back_unauthenticated_on_403_and_caps_size(self) -> None:
        big_text = "line\n" * 3000
        encoded = base64.b64encode(big_text.encode("utf-8")).decode("ascii")
        auth_headers_seen: list[str | None] = []

        def fake_open(req: Request, timeout=None):
            auth = req.get_header("Authorization")
            auth_headers_seen.append(auth)
            if auth:
                raise HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b"forbidden"))
            return _mock_http_response({
                "type": "file",
                "encoding": "base64",
                "size": len(big_text),
                "content": encoded,
            })

        with mock.patch.object(api, "_open_request", side_effect=fake_open):
            res = read_repo_file("deploy/charts/litellm-helm/values.yaml", token="ghp_scoped", max_chars=500)

        self.assertEqual(len(auth_headers_seen), 2)
        self.assertIsNotNone(auth_headers_seen[0])
        self.assertIsNone(auth_headers_seen[1])
        self.assertTrue(res["truncated"])
        self.assertLessEqual(len(res["content"]), 500)

    def test_support_agent_wires_search_code_and_read_repo_file_end_to_end(self) -> None:
        tool_names = {t["name"] for t in support_agent.TOOLS}
        self.assertIn("search_code", tool_names)
        self.assertIn("read_repo_file", tool_names)
        self.assertIn("search_code", support_agent.PROMPT)
        self.assertIn("read_repo_file", support_agent.PROMPT)

        cfg = _make_config(review_model="anthropic/claude-sonnet-5-5")
        posted: list[tuple[str, str]] = []
        turn = {"n": 0}
        ingress_url = "https://github.com/BerriAI/litellm/blob/main/deploy/charts/litellm-helm/templates/ingress.yaml"

        def fake_responses(_model, input_data, **kwargs):
            turn["n"] += 1
            if turn["n"] == 1:
                passed_names = {t["name"] for t in (kwargs.get("tools") or [])}
                self.assertIn("search_code", passed_names)
                self.assertIn("read_repo_file", passed_names)
                return ResponsesResult(
                    id="r1",
                    text="",
                    tool_calls=(
                        ResponseToolCall("c1", "search_code", '{"query": "ingress hosts", "path": "deploy/charts/litellm-helm"}', {"query": "ingress hosts", "path": "deploy/charts/litellm-helm"}),
                    ),
                )
            if turn["n"] == 2:
                return ResponsesResult(
                    id="r2",
                    text="",
                    tool_calls=(
                        ResponseToolCall("c2", "read_repo_file", '{"path": "deploy/charts/litellm-helm/templates/ingress.yaml"}', {"path": "deploy/charts/litellm-helm/templates/ingress.yaml"}),
                    ),
                )
            dec = {
                "action": "reply",
                "confidence": 0.92,
                "reply": f"Yes, `ingress.hosts` in `values.yaml` accepts a list of hosts and `templates/ingress.yaml` iterates over `.Values.ingress.hosts`. {ingress_url}",
                "citations": [ingress_url],
            }
            return ResponsesResult(
                id="r3",
                text="",
                tool_calls=(ResponseToolCall("c3", "submit_support_decision", json.dumps(dec), dec),),
            )

        outcome = answer_support_question(
            cfg,
            "555666777",
            "Does the litellm helm chart support multi-host ingress?",
            kb=self.kb,
            responses_fn=fake_responses,
            code_search_fn=lambda q, path="", limit=5: {
                "available": True,
                "count": 1,
                "hits": [{"path": "deploy/charts/litellm-helm/templates/ingress.yaml", "url": ingress_url}],
            },
            repo_file_fn=lambda path, start_line=None, end_line=None: {
                "path": path,
                "type": "file",
                "url": ingress_url,
                "content": "{{- range .Values.ingress.hosts }}\n- host: {{ .host }}\n{{- end }}",
            },
            poster=lambda ch, body: (posted.append((ch, body)) or {"id": "msg_helm_1"}),
            bypass_cooldown=True,
            route_info={"should_reply": True, "intent": "support_question"},
        )

        self.assertEqual(outcome.action, "reply")
        self.assertTrue(outcome.posted)
        self.assertIn(ingress_url, outcome.citations)
        self.assertEqual(len(posted), 1)
        self.assertIn("ingress.hosts", posted[0][1])


class GraphQLAllowlistAndCrawlRegressionTests(unittest.TestCase):
    def test_validate_request_allows_backfill_graphql_and_blocks_bad_payloads(self) -> None:
        # Read-only GraphQL queries (including backfill queries and query(...) without space) are allowed.
        for query in (
            _BACKFILL_PRS_QUERY,
            _BACKFILL_ISSUES_QUERY,
            "query($owner: String!) { repository(owner: $owner, name: \"litellm\") { id } }",
            "{ viewer { login } }",
        ):
            req = Request(
                "https://api.github.com/graphql",
                data=json.dumps({"query": query, "variables": {"owner": "BerriAI"}}).encode("utf-8"),
                method="POST",
            )
            api._validate_request(req)

        # Malformed payload from swapped (query, variables, token) args must stay blocked.
        swapped = Request(
            "https://api.github.com/graphql",
            data=json.dumps({"query": {"owner": "BerriAI"}, "variables": "ghp_tok"}).encode("utf-8"),
            method="POST",
        )
        with self.assertRaises(ValueError):
            api._validate_request(swapped)

        # Non-allowlisted mutations, GET, query strings, and unknown hosts stay blocked.
        for bad_req in (
            Request("https://api.github.com/graphql", method="GET"),
            Request(
                "https://api.github.com/graphql?foo=1",
                data=json.dumps({"query": "{ viewer { login } }"}).encode("utf-8"),
                method="POST",
            ),
            Request(
                "https://api.github.com/graphql",
                data=json.dumps({"query": "mutation { closeIssue(input: {}) { clientMutationId } }"}).encode("utf-8"),
                method="POST",
            ),
            Request(
                "https://evil.example.com/graphql",
                data=json.dumps({"query": "{ viewer { login } }"}).encode("utf-8"),
                method="POST",
            ),
        ):
            with self.assertRaises(ValueError):
                api._validate_request(bad_req)

    def test_contributor_backfill_and_incremental_sync_use_real_github_graphql_client(self) -> None:
        cfg = _make_config(github_token="ghp_real_crawl_tok")
        store = Store(":memory:")
        self.addCleanup(store.close)
        now = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
        seen_requests: list[tuple[str, str | None, dict]] = []

        def fake_open(req: Request, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            seen_requests.append((req.full_url, req.get_header("Authorization"), body))
            if "pullRequests(" in body["query"]:
                return _mock_http_response({
                    "data": {
                        "rateLimit": {"remaining": 4900, "resetAt": "2026-12-17T13:00:00Z", "cost": 1},
                        "repository": {
                            "pullRequests": {
                                "pageInfo": {"hasNextPage": False, "endCursor": "CUR_PR_END"},
                                "nodes": [
                                    {
                                        "number": 42,
                                        "title": "Fix helm multi-host ingress",
                                        "state": "MERGED",
                                        "url": "https://github.com/BerriAI/litellm/pull/42",
                                        "createdAt": "2026-12-17T10:00:00Z",
                                        "updatedAt": "2026-12-17T11:00:00Z",
                                        "mergedAt": "2026-12-17T11:00:00Z",
                                        "authorAssociation": "FIRST_TIME_CONTRIBUTOR",
                                        "author": {"__typename": "User", "login": "helm-contrib", "databaseId": 88001},
                                        "commits": {"nodes": []},
                                        "reviews": {"nodes": []},
                                        "comments": {"nodes": []},
                                    }
                                ],
                            }
                        },
                    }
                })
            return _mock_http_response({
                "data": {
                    "rateLimit": {"remaining": 4899, "resetAt": "2026-12-17T13:00:00Z", "cost": 1},
                    "repository": {
                        "issues": {
                            "pageInfo": {"hasNextPage": False, "endCursor": "CUR_ISS_END"},
                            "nodes": [],
                        }
                    },
                }
            })

        with mock.patch.object(api, "_open_request", side_effect=fake_open):
            bf = run_github_history_backfill(
                cfg,
                store,
                now=now,
                pace_seconds=0.0,
                allow_rest_lookup=False,
            )
            inc = run_github_incremental_sync(
                cfg,
                store,
                now=now,
                pace_seconds=0.0,
                allow_rest_lookup=False,
            )

        self.assertEqual(bf["status"], "completed")
        self.assertEqual(bf["items_processed"], 1)
        self.assertEqual(inc["status"], "completed")
        self.assertGreaterEqual(len(seen_requests), 4)
        for url, auth, body in seen_requests:
            self.assertEqual(url, "https://api.github.com/graphql")
            self.assertEqual(auth, "Bearer ghp_real_crawl_tok")
            self.assertIsInstance(body["query"], str)
            self.assertIsInstance(body["variables"], dict)
        self.assertIsNotNone(store.get_contributor("gh:88001"))


class RerankAndIssueSearchCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kb = _make_kb(self.tmp.name)

    def test_rerank_kb_hits_raises_max_tokens_to_400(self) -> None:
        cfg = _make_config()
        hits = self.kb.search("helm proxy virtual keys fallbacks", limit=6)
        self.assertGreaterEqual(len(hits), 3)
        captured: dict = {}

        def fake_complete_litellm(model, messages, **kwargs):
            captured["model"] = model
            captured.update(kwargs)
            return json.dumps({"indices": [2, 1, 3]})

        with mock.patch("aria.pr_review.review_llm.complete_litellm", side_effect=fake_complete_litellm):
            ordered = support_agent._rerank_kb_hits(cfg, "how do I set virtual key budget?", hits, limit=3)

        self.assertEqual(captured.get("max_tokens"), 400)
        self.assertEqual(ordered[0].doc.url, hits[1].doc.url)

    def test_search_github_issues_422_fallback_logs_at_debug_and_sanitizes_query(self) -> None:
        seen: list[tuple[str, str | None]] = []

        def fake_get_json(url: str, token: str | None, **_kw):
            seen.append((url, token))
            if token:
                raise RuntimeError("api.github.com returned HTTP 422")
            return {
                "items": [
                    {
                        "number": 555,
                        "title": "Helm ingress multi-host",
                        "state": "open",
                        "html_url": "https://github.com/BerriAI/litellm/issues/555",
                        "body": "Use ingress.hosts list",
                    }
                ]
            }

        support_agent._SUPPORT_SEARCH_SCOPE_WARNED = False
        with self.assertLogs(level="DEBUG") as logs:
            issues = search_github_issues(
                'repo:BerriAI/litellm "helm ingress',
                repository="BerriAI/litellm",
                token="ghp_tok",
                get_json=fake_get_json,
            )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["number"], 555)
        self.assertEqual([tok for _u, tok in seen], ["ghp_tok", None])
        # Duplicate repo qualifier and unmatched quote were stripped before URL encoding.
        self.assertEqual(seen[0][0].count("repo%3A"), 1)
        self.assertNotIn("%22", seen[0][0])
        # 422 fallback logged at DEBUG, NOT WARNING token_search_scope_problem.
        warn_records = [r for r in logs.records if r.levelno >= logging.WARNING]
        self.assertEqual(warn_records, [])
        self.assertTrue(any("HTTP 422" in m for m in logs.output))


if __name__ == "__main__":
    unittest.main()
