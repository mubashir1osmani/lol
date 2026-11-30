import unittest

from aria.core.config import get_config, replace_retired_model
from aria.core.routing import FALLBACK_REVIEW_MODEL, select_review_model

_ENV = {
    "DISCORD_BOT_TOKEN": "token",
    "OSS_CONTRIBUTIONS_CHANNEL_ID": "123",
    "ANNOUNCEMENTS_CHANNEL_ID": "456",
    "PR_REVIEW_ENABLED": "true",
    "DISCORD_GUILD_ID": "333",
    "DISCORD_APPLICATION_ID": "444",
    "DISCORD_PUBLIC_KEY": "ab" * 32,
    "REVIEW_CHANNEL_IDS": "789",
}


class RetiredModelTests(unittest.TestCase):
    def test_replace_retired_model_keeps_provider_prefix(self):
        self.assertEqual(replace_retired_model("anthropic/claude-sonnet-4-5"), "anthropic/claude-sonnet-5-5")
        self.assertEqual(replace_retired_model("claude-sonnet-4-5-20250929"), "claude-sonnet-5-5")
        self.assertEqual(replace_retired_model("anthropic/claude-opus-5-5"), "anthropic/claude-opus-5-5")
        self.assertEqual(replace_retired_model("openai/gpt-4o-mini"), "openai/gpt-4o-mini")

    def test_prod_env_review_model_sonnet_4_5_never_routes_to_retired_model(self):
        # Production Render env has REVIEW_MODEL=anthropic/claude-sonnet-4-5; it became the
        # review fallback / budget-degrade target and Anthropic returned not_found_error.
        with self.assertLogs(level="WARNING"):
            config = get_config(_ENV | {
                "REVIEW_MODEL": "anthropic/claude-sonnet-4-5",
                "MATCH_MODEL": "anthropic/claude-sonnet-4-5",
                "REVIEW_FALLBACK_MODEL": "anthropic/claude-sonnet-4-5",
            })
        self.assertEqual(config.review_model, "anthropic/claude-sonnet-5-5")
        self.assertEqual(config.match_model, "anthropic/claude-sonnet-5-5")
        self.assertEqual(config.review_fallback_model, "anthropic/claude-sonnet-5-5")
        route = select_review_model(config, "review", diff_lines=300)
        self.assertNotIn("sonnet-4-5", route.primary)
        self.assertEqual(route.fallback, FALLBACK_REVIEW_MODEL)


if __name__ == "__main__":
    unittest.main()
