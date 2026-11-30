import json
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from aria.core import message_router
from aria.core.config import get_config
from aria.core.gateway import (
    _dispatch_gateway_message,
    _message_payload,
    build_intents,
)
from aria.core.store import Store
from aria.support.support_agent import (
    AGENT_NAME,
    PROMPT,
    LiteLLMKnowledgeBase,
    answer_support_question,
    format_support_reply,
    handle_routed_message,
    is_reply_to_other_human,
    is_support_channel_allowed,
    refresh_knowledge_base,
    reset_support_cooldowns,
)
from aria.core.tracing import (
    AGENT_SOURCE_TITLE_ATTR,
    AGENT_SOURCE_TYPE_ATTR,
    AGENT_SOURCE_URL_ATTR,
    OPENINFERENCE_AGENT_NAME_ATTR,
    OPENINFERENCE_SPAN_KIND_AGENT,
    OPENINFERENCE_SPAN_KIND_ATTR,
    _reset_tracing_state,
    install_tracer_provider,
)

_SAMPLE_LLMS = """# LiteLLM Docs
- [Virtual Keys](https://docs.litellm.ai/docs/proxy/virtual_keys): Generate virtual keys and set max_budget limits on the LiteLLM proxy.
- [Router Fallbacks](https://docs.litellm.ai/docs/proxy/reliability): Configure model fallbacks and retries in config.yaml.
"""


def _minimal_env(temp_dir: str, **extra: str) -> dict[str, str]:
    env = {
        "DISCORD_BOT_TOKEN": "discord-token",
        "DISCORD_GUILD_ID": "123456789012345678",
        "DISCORD_APPLICATION_ID": "999999999999999999",
        "DISCORD_PUBLIC_KEY": "a" * 64,
        "OSS_CONTRIBUTIONS_CHANNEL_ID": "111111111111111111",
        "ANNOUNCEMENTS_CHANNEL_ID": "222222222222222222",
        "ROLES_DB_PATH": str(Path(temp_dir) / "roles.db"),
        "STATE_FILE": str(Path(temp_dir) / "state.json"),
    }
    env.update(extra)
    return env


def _mock_kb(store: Store) -> LiteLLMKnowledgeBase:
    kb = LiteLLMKnowledgeBase(
        store=store,
        llms_txt_fetcher=lambda: _SAMPLE_LLMS,
        blog_rss_fetcher=lambda: "",
        readme_fetcher=lambda: "",
        doc_page_fetcher=lambda _u: "# Virtual Keys\nUse `/key/generate` with `max_budget`.",
    )
    kb.refresh()
    return kb


class _Span:
    def __init__(self, name: str, parent_id: int | None, span_id: int):
        self.name = name
        self.parent_id = parent_id
        self.span_id = span_id
        self.attributes: dict[str, object] = {}

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, _name: str, _attributes=None) -> None:
        return None


class _MemoryTracer:
    def __init__(self) -> None:
        self.finished: list[_Span] = []
        self._stack: list[_Span] = []
        self._next_id = 1

    def get_tracer(self, _name: str = "contributor_bot"):
        return self

    def force_flush(self, _timeout_millis: int = 30000) -> bool:
        return True

    @contextmanager
    def start_as_current_span(self, name: str):
        parent = self._stack[-1].span_id if self._stack else None
        span = _Span(name, parent, self._next_id)
        self._next_id += 1
        self._stack.append(span)
        try:
            yield span
        finally:
            self._stack.pop()
            self.finished.append(span)


class SupportAgentDefaultOnTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_tracing_state()
        reset_support_cooldowns()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "roles.db")
        self.store = Store(self.db_path)
        self.addCleanup(self.store.close)
        self.addCleanup(_reset_tracing_state)
        self.addCleanup(reset_support_cooldowns)

    def test_on_by_default_in_any_guild_channel_and_thread_without_env_var(self) -> None:
        cfg = get_config(_minimal_env(self.tmp.name))
        self.assertFalse(hasattr(cfg, "support_agent_enabled"))
        self.assertEqual(cfg.support_agent_channel_ids, ())
        self.assertEqual(cfg.support_agent_exclude_channel_ids, ())

        self.assertTrue(is_support_channel_allowed(cfg, "999999999999999999"))
        self.assertTrue(is_support_channel_allowed(cfg, "888888888888888888", parent_id="777777777777777777"))
        self.assertFalse(is_support_channel_allowed(cfg, ""))

        narrowed = get_config(
            _minimal_env(self.tmp.name, SUPPORT_AGENT_CHANNEL_IDS="444444444444444444")
        )
        self.assertTrue(is_support_channel_allowed(narrowed, "444444444444444444"))
        self.assertTrue(is_support_channel_allowed(narrowed, "555555555555555555", parent_id="444444444444444444"))
        self.assertFalse(is_support_channel_allowed(narrowed, "999999999999999999"))

        excluded = get_config(
            _minimal_env(self.tmp.name, SUPPORT_AGENT_EXCLUDE_CHANNEL_IDS="666666666666666666")
        )
        self.assertFalse(is_support_channel_allowed(excluded, "666666666666666666"))
        self.assertFalse(is_support_channel_allowed(excluded, "555555555555555555", parent_id="666666666666666666"))
        self.assertTrue(is_support_channel_allowed(excluded, "999999999999999999"))

    def test_gateway_dispatches_all_guild_channels_and_non_review_threads_not_dms(self) -> None:
        cfg = get_config(
            _minimal_env(
                self.tmp.name,
                PR_REVIEW_ENABLED="true",
                REVIEW_CHANNEL_IDS="333333333333333333",
                REVIEW_MODEL="anthropic/claude-sonnet-4-5",
                SUPPORT_AGENT_EXCLUDE_CHANNEL_IDS="666666666666666666",
            )
        )
        dispatched: list[tuple[str, str]] = []

        def fake_worker(fn, args, name):
            dispatched.append((name, fn.__name__))

        # 1. Arbitrary guild text channel (not review channel) -> message-router
        res_general = _dispatch_gateway_message(
            cfg,
            self.store,
            {
                "id": "700000000000000001",
                "guild_id": "123456789012345678",
                "channel_id": "999999999999999999",
                "author": {"id": "42", "bot": False},
                "content": "how do i set max_budget on virtual keys?",
            },
            is_thread=False,
            channel_type=0,
            worker_starter=fake_worker,
        )
        self.assertEqual(res_general, "message-router")

        # 2. Non-review guild thread (e.g. #help forum thread) -> message-router
        res_thread = _dispatch_gateway_message(
            cfg,
            self.store,
            {
                "id": "700000000000000002",
                "guild_id": "123456789012345678",
                "channel_id": "888888888888888888",
                "parent_id": "999999999999999999",
                "author": {"id": "42", "bot": False},
                "content": "how do i configure router fallbacks?",
            },
            is_thread=True,
            channel_type=11,
            worker_starter=fake_worker,
        )
        self.assertEqual(res_thread, "message-router")

        # 3. Thread under PR review channel -> review-followup (not support)
        res_review_thread = _dispatch_gateway_message(
            cfg,
            self.store,
            {
                "id": "700000000000000003",
                "guild_id": "123456789012345678",
                "channel_id": "888888888888888889",
                "parent_id": "333333333333333333",
                "author": {"id": "42", "bot": False},
                "content": "can you recheck this PR?",
            },
            is_thread=True,
            channel_type=11,
            worker_starter=fake_worker,
        )
        self.assertEqual(res_review_thread, "review-followup")

        # 4. Support-excluded channel: still routed for PR reviews when
        # REVIEW_WATCH_ALL_CHANNELS defaults to true, while threads under it are ignored.
        # When REVIEW_WATCH_ALL_CHANNELS=false, both are ignored.
        self.assertEqual(
            _dispatch_gateway_message(
                cfg,
                self.store,
                {
                    "id": "700000000000000004",
                    "guild_id": "123456789012345678",
                    "channel_id": "666666666666666666",
                    "author": {"id": "42", "bot": False},
                    "content": "how do i set virtual keys?",
                },
                is_thread=False,
                channel_type=0,
                worker_starter=fake_worker,
            ),
            "message-router",
        )
        cfg_narrow_review = get_config(
            _minimal_env(
                self.tmp.name,
                PR_REVIEW_ENABLED="true",
                REVIEW_CHANNEL_IDS="333333333333333333",
                REVIEW_WATCH_ALL_CHANNELS="false",
                REVIEW_MODEL="anthropic/claude-sonnet-4-5",
                SUPPORT_AGENT_EXCLUDE_CHANNEL_IDS="666666666666666666",
            )
        )
        self.assertIsNone(
            _dispatch_gateway_message(
                cfg_narrow_review,
                self.store,
                {
                    "id": "700000000000000004",
                    "guild_id": "123456789012345678",
                    "channel_id": "666666666666666666",
                    "author": {"id": "42", "bot": False},
                    "content": "how do i set virtual keys?",
                },
                is_thread=False,
                channel_type=0,
                worker_starter=fake_worker,
            )
        )
        self.assertIsNone(
            _dispatch_gateway_message(
                cfg,
                self.store,
                {
                    "id": "700000000000000005",
                    "guild_id": "123456789012345678",
                    "channel_id": "888888888888888890",
                    "parent_id": "666666666666666666",
                    "author": {"id": "42", "bot": False},
                    "content": "how do i set virtual keys?",
                },
                is_thread=True,
                channel_type=11,
                worker_starter=fake_worker,
            )
        )

        # 5. DM (no guild_id or DM channel_type=1), bot, and webhook -> ignored
        self.assertIsNone(
            _dispatch_gateway_message(
                cfg,
                self.store,
                {
                    "id": "700000000000000006",
                    "channel_id": "999999999999999999",
                    "author": {"id": "42", "bot": False},
                    "content": "how do i set virtual keys?",
                },
                is_thread=False,
                channel_type=1,
                worker_starter=fake_worker,
            )
        )
        self.assertIsNone(
            _dispatch_gateway_message(
                cfg,
                self.store,
                {
                    "id": "700000000000000007",
                    "guild_id": "123456789012345678",
                    "channel_id": "999999999999999999",
                    "author": {"id": "42", "bot": False},
                    "webhook_id": "555555555555555555",
                    "content": "how do i set virtual keys?",
                },
                is_thread=False,
                channel_type=0,
                worker_starter=fake_worker,
            )
        )

        # 6. Intents use only existing message_content + guild_messages (no dm_messages).
        class _FakeIntents:
            def __init__(self) -> None:
                self.guilds = False
                self.emojis_and_stickers = False
                self.guild_messages = False
                self.message_content = False
                self.members = False
                self.dm_messages = False

            @classmethod
            def none(cls):
                return cls()

        fake_discord = types.SimpleNamespace(Intents=_FakeIntents)
        intents = build_intents(fake_discord, members=False)
        self.assertTrue(intents.guilds)
        self.assertTrue(intents.guild_messages)
        self.assertTrue(intents.message_content)
        self.assertFalse(intents.dm_messages)
        self.assertFalse(intents.members)

    def test_pr_review_requests_still_route_to_pr_review_agent_first(self) -> None:
        cfg = get_config(
            _minimal_env(
                self.tmp.name,
                PR_REVIEW_ENABLED="true",
                REVIEW_CHANNEL_IDS="333333333333333333",
                REVIEW_MODEL="anthropic/claude-sonnet-4-5",
            )
        )
        pr_msg = {
            "id": "710000000000000001",
            "author": {"id": "42", "bot": False},
            "content": "can you review https://github.com/BerriAI/litellm/pull/999?",
        }
        d_review = message_router.classify_route(cfg, "333333333333333333", pr_msg)
        self.assertEqual(d_review.target, message_router.ROUTE_PR_REVIEW)
        self.assertEqual(d_review.pr_numbers, (999,))

        # REVIEW_WATCH_ALL_CHANNELS defaults to true, so PR links in other channels also route to PR review.
        d_other = message_router.classify_route(cfg, "999999999999999999", pr_msg)
        self.assertEqual(d_other.target, message_router.ROUTE_PR_REVIEW)
        self.assertEqual(d_other.pr_numbers, (999,))

        # With REVIEW_WATCH_ALL_CHANNELS=false, PR link in another channel is never misrouted to support_agent.
        cfg_narrow = get_config(
            _minimal_env(
                self.tmp.name,
                PR_REVIEW_ENABLED="true",
                REVIEW_CHANNEL_IDS="333333333333333333",
                REVIEW_WATCH_ALL_CHANNELS="false",
                REVIEW_MODEL="anthropic/claude-sonnet-4-5",
            )
        )
        d_other_narrow = message_router.classify_route(cfg_narrow, "999999999999999999", pr_msg)
        self.assertEqual(d_other_narrow.target, message_router.ROUTE_NONE)

    def test_skips_dm_and_replies_to_other_humans_while_allowing_replies_to_bot_or_self(self) -> None:
        cfg = get_config(_minimal_env(self.tmp.name))
        tracer = _MemoryTracer()
        install_tracer_provider(tracer)

        # DM message -> skipped with zero spans.
        dm_msg = {
            "id": "720000000000000001",
            "channel_type": 1,
            "author": {"id": "10", "bot": False},
            "content": "how do i set virtual keys on litellm proxy?",
        }
        self.assertEqual(message_router.classify_route(cfg, "999", dm_msg).target, message_router.ROUTE_NONE)
        self.assertEqual(handle_routed_message(cfg, self.store, "999", dm_msg).reason, "dm_channel")

        # Reply to another human (resolved reference captured by gateway _message_payload).
        fake_discord_reply = types.SimpleNamespace(
            id=720000000000000002,
            content="Wait how did you configure your docker compose for that?",
            webhook_id=None,
            author=types.SimpleNamespace(id=10, bot=False),
            channel=types.SimpleNamespace(id=999999999999999999, type=0, parent_id=None),
            reference=types.SimpleNamespace(
                message_id=720000000000000000,
                channel_id=999999999999999999,
                resolved=types.SimpleNamespace(author=types.SimpleNamespace(id=20, bot=False)),
            ),
            mentions=[],
            guild=types.SimpleNamespace(id=123456789012345678),
        )
        reply_payload = _message_payload(fake_discord_reply, bot_user_id="999000")
        self.assertTrue(is_reply_to_other_human(reply_payload))
        d_reply = message_router.route_and_dispatch_message(cfg, self.store, "999999999999999999", reply_payload)
        self.assertEqual(d_reply.target, message_router.ROUTE_NONE)
        self.assertEqual(d_reply.reason, "reply_to_human")

        # Uncached reply without mentioning the bot -> also conservatively skipped.
        uncached_reply = {
            "id": "720000000000000003",
            "type": 19,
            "bot_user_id": "999000",
            "author": {"id": "10", "bot": False},
            "content": "did that config change work for you?",
            "message_reference": {"message_id": "720000000000000000"},
        }
        self.assertTrue(is_reply_to_other_human(uncached_reply))
        self.assertEqual(
            message_router.classify_route(cfg, "999999999999999999", uncached_reply).reason,
            "reply_to_human",
        )
        self.assertEqual(tracer.finished, [])

        # Reply directly to Aria -> allowed!
        reply_to_bot = {
            "id": "720000000000000004",
            "type": 19,
            "bot_user_id": "999000",
            "author": {"id": "10", "bot": False},
            "content": "how do i set max_budget on that key?",
            "message_reference": {"message_id": "720000000000000000", "author_id": "999000", "author_bot": True},
        }
        self.assertFalse(is_reply_to_other_human(reply_to_bot))
        self.assertEqual(
            message_router.classify_route(cfg, "999999999999999999", reply_to_bot).target,
            message_router.ROUTE_SUPPORT,
        )

        # Reply to self -> allowed!
        reply_to_self = {
            "id": "720000000000000005",
            "type": 19,
            "bot_user_id": "999000",
            "author": {"id": "10", "bot": False},
            "content": "also how do i enable retries in config.yaml?",
            "message_reference": {"message_id": "720000000000000000", "author_id": "10", "author_bot": False},
        }
        self.assertFalse(is_reply_to_other_human(reply_to_self))

        # Reply to another human that explicitly mentions Aria -> allowed!
        reply_mentioning_bot = {
            "id": "720000000000000006",
            "type": 19,
            "bot_user_id": "999000",
            "author": {"id": "10", "bot": False},
            "content": "<@999000> how do i configure fallbacks in config.yaml?",
            "mentions": [{"id": "999000", "bot": True}],
            "message_reference": {"message_id": "720000000000000000", "author_id": "20", "author_bot": False},
        }
        self.assertFalse(is_reply_to_other_human(reply_mentioning_bot))

    def test_persisted_message_id_dedupe_and_tracing_across_restarts(self) -> None:
        cfg = get_config(_minimal_env(self.tmp.name))
        kb = _mock_kb(self.store)
        tracer = _MemoryTracer()
        install_tracer_provider(tracer)

        llm_calls: list[str] = []
        posted: list[tuple[str, str]] = []

        def fake_complete(_sys: str, user: str) -> str:
            llm_calls.append(user)
            return json.dumps({
                "action": "reply",
                "confidence": 0.92,
                "reply": "Use `/key/generate` with `max_budget`. Docs: https://docs.litellm.ai/docs/proxy/virtual_keys",
                "citations": ["https://docs.litellm.ai/docs/proxy/virtual_keys"],
            })

        def fake_poster(channel_id: str, content: str) -> dict:
            posted.append((channel_id, content))
            return {"id": f"88000000000000000{len(posted)}"}

        msg = {
            "id": "730000000000000001",
            "guild_id": "123456789012345678",
            "channel_id": "999999999999999999",
            "author": {"id": "42", "bot": False},
            "content": "how do i set max_budget on LiteLLM virtual keys?",
        }

        d1 = message_router.route_and_dispatch_message(
            cfg,
            self.store,
            "999999999999999999",
            msg,
            kb=kb,
            support_complete=fake_complete,
            support_poster=fake_poster,
        )
        self.assertEqual(d1.target, message_router.ROUTE_SUPPORT)
        self.assertEqual(len(llm_calls), 1)
        self.assertEqual(len(posted), 1)
        self.assertTrue(self.store.has_support_reply("730000000000000001"))

        # Verify support_agent root span + agent.source.* attributes.
        agent_spans = [
            s for s in tracer.finished
            if s.attributes.get(OPENINFERENCE_SPAN_KIND_ATTR) == OPENINFERENCE_SPAN_KIND_AGENT
        ]
        self.assertEqual(len(agent_spans), 1)
        self.assertEqual(agent_spans[0].attributes.get(OPENINFERENCE_AGENT_NAME_ATTR), AGENT_NAME)
        self.assertEqual(agent_spans[0].attributes.get(AGENT_SOURCE_TYPE_ATTR), "discord")
        self.assertEqual(
            agent_spans[0].attributes.get(AGENT_SOURCE_URL_ATTR),
            "https://discord.com/channels/123456789012345678/999999999999999999/730000000000000001",
        )
        self.assertTrue(agent_spans[0].attributes.get(AGENT_SOURCE_TITLE_ATTR))

        # Simulate process restart (clear in-memory cooldowns + reopen SQLite store).
        reset_support_cooldowns()
        reopened = Store(self.db_path)
        self.addCleanup(reopened.close)
        self.assertTrue(reopened.has_support_reply("730000000000000001"))

        # Re-delivering the exact same message_id -> never replies twice, zero new LLM calls/posts!
        d2 = message_router.route_and_dispatch_message(
            cfg,
            reopened,
            "999999999999999999",
            msg,
            kb=kb,
            support_complete=fake_complete,
            support_poster=fake_poster,
        )
        self.assertEqual(d2.target, message_router.ROUTE_NONE)
        self.assertEqual(d2.reason, "already_replied")
        direct = answer_support_question(
            cfg,
            "999999999999999999",
            msg["content"],
            store=reopened,
            kb=kb,
            complete=fake_complete,
            poster=fake_poster,
            bypass_cooldown=True,
            message_id=msg["id"],
        )
        self.assertEqual(direct.action, "skipped")
        self.assertEqual(direct.reason, "already_replied")
        self.assertEqual(len(llm_calls), 1)
        self.assertEqual(len(posted), 1)

    def test_refresh_knowledge_base_runs_by_default(self) -> None:
        cfg = get_config(_minimal_env(self.tmp.name))
        with mock.patch.object(LiteLLMKnowledgeBase, "is_stale", return_value=True), \
             mock.patch.object(LiteLLMKnowledgeBase, "refresh", return_value=3) as refresh:
            count = refresh_knowledge_base(cfg, self.store)
        self.assertEqual(count, 3)
        refresh.assert_called_once()

    def test_format_support_reply_scrubs_ai_tells_headings_bullets_and_signoffs(self) -> None:
        self.assertIn("1-3 short sentences", PROMPT)
        self.assertIn("No bullet dumps", PROMPT)
        self.assertIn("No sign-offs", PROMPT)

        raw = (
            "Great question! ## Virtual Keys 🚀\n\n"
            "**Steps:**\n"
            "- Call `POST /key/generate` with `max_budget` — that caps spend per key\n"
            "- Optionally pass `budget_duration` (like `30d`) to reset automatically\n"
            "- Check usage via `/key/info`\n"
            "- Extra bullet that should be dropped\n\n"
            "Hope this helps! Let me know if you have any questions!\n"
            "Cheers,\n"
            "Aria"
        )
        cleaned = format_support_reply(
            raw,
            cited_urls=["https://docs.litellm.ai/docs/proxy/virtual_keys"],
        )
        lowered = cleaned.lower()
        self.assertNotIn("great question", lowered)
        self.assertNotIn("##", cleaned)
        self.assertNotIn("**steps:**", lowered)
        self.assertNotIn("🚀", cleaned)
        self.assertNotIn("—", cleaned)
        self.assertNotIn("\n- ", cleaned)
        self.assertNotIn("extra bullet that should be dropped", lowered)
        self.assertNotIn("hope this helps", lowered)
        self.assertNotIn("let me know if you have any questions", lowered)
        self.assertNotIn("cheers", lowered)
        self.assertIn("POST /key/generate", cleaned)
        self.assertIn("https://docs.litellm.ai/docs/proxy/virtual_keys", cleaned)

    def test_format_support_reply_preserves_fenced_yaml_and_redacts_secrets(self) -> None:
        raw = (
            "Sure! Here's how:\n"
            "Set `fallbacks` under `router_settings` with your key sk-secret123456789012345678:\n"
            "```yaml\n"
            "router_settings:\n"
            "  fallbacks:\n"
            "    - {\"gpt-4o\": [\"claude-3-5-sonnet\"]}\n"
            "```\n"
            "Feel free to reach out if you need anything else!"
        )
        cleaned = format_support_reply(
            raw,
            cited_urls=["https://docs.litellm.ai/docs/proxy/reliability"],
        )
        self.assertIn("```yaml\nrouter_settings:\n  fallbacks:\n    - {\"gpt-4o\": [\"claude-3-5-sonnet\"]}\n```", cleaned)
        self.assertNotIn("sk-secret123456789012345678", cleaned)
        self.assertNotIn("feel free to reach out", cleaned.lower())
        self.assertFalse(cleaned.lower().startswith("sure"))
        self.assertIn("https://docs.litellm.ai/docs/proxy/reliability", cleaned)


if __name__ == "__main__":
    unittest.main()
