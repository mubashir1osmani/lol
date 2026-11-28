"""Engagement Agent (``engagement_agent``).

Dedicated top-level OpenInference ``AGENT`` module owning contributor recognition:
- Role matching (``role_matcher`` child span): GitHub enrichment (GraphQL + REST),
  message-evidence identity notes, list-wise LLM matching, negative cache
- Contributor role grants & daily/boot revalidation with Discord guild presence
  + LiteLLM GitHub as source of truth (announcements remain gated by
  ``ROLES_ANNOUNCE_ENABLED``, default ``false``)
- Weekly community merged-PR summary (``weekly_summary`` child span)
"""

from __future__ import annotations

from datetime import datetime

from . import sdk_runner
from .config import Config
from .schedule import UTC
from .sdk_runner import build_agent, configure_sdk_tracing, extract_final_output, run_agent_sync
from .store import Store
from .tracing import (
    AGENT_ENGAGEMENT,
    agent_span,
    build_sdk_trace_metadata,
    configure_litellm_tracing,
)

AGENT_NAME = AGENT_ENGAGEMENT

PROMPT = (
    "Match external LiteLLM GitHub contributors to Discord guild members using "
    "GitHub profile/commit enrichment, PR-link message evidence, and guild member "
    "metadata, then summarize merged PRs into a warm, concise weekly community thank-you."
)

ROLE_MATCHER_INSTRUCTIONS = (
    "You match a GitHub contributor to the correct Discord member from a shortlist of up to 5 candidates, "
    "or choose 'none of these' (discord_id: null) if none is clearly the same person. "
    "You MUST require at least 2 independent corroborating signals AND confidence >= 0.85 to select a candidate. "
    "Never accept on a single signal, common first name, or weak coincidence — return discord_id: null instead. "
    "Return ONLY one JSON object with keys: "
    "discord_id (string matching one candidate's discord_id, or null for none of these), "
    "confidence (float 0.0 to 1.0), "
    "reason (short plain-English explanation), "
    "evidence (array of >= 2 distinct concrete corroborating signals used, e.g. ['name matches global_name', 'twitter matches username', 'posted PR link']). "
    "No markdown fences."
)

WEEKLY_SUMMARY_INSTRUCTIONS = (
    "Rewrite each pull request title as a casual, lowercase plain-English summary "
    "of roughly 6 to 8 words. Drop conventional-commit prefixes (like fix(...): or feat:) "
    "and ticket/issue IDs. No trailing punctuation, no links, no mentions. "
    "Reply with a single JSON object mapping each PR number string to its summary."
)


def _load_sdk():
    """Import the OpenAI Agents SDK lazily (patchable in unit tests)."""
    return sdk_runner.load_sdk()


def build_role_matcher_agent(
    sdk,
    *,
    model: str,
    session_id: str,
    github_login: str,
):
    """Build the OpenAI Agents SDK ``Agent`` for contributor role matching."""
    metadata = build_sdk_trace_metadata(
        AGENT_NAME,
        session_id=session_id,
        extra={"github_login": github_login},
    )
    return build_agent(
        sdk,
        name="engagement_role_matcher",
        instructions=ROLE_MATCHER_INSTRUCTIONS,
        model=model,
        tools=(),
        temperature=0.2,
        max_tokens=700,
        metadata=metadata,
    )


def run_role_matcher_agent(
    config: Config | None,
    *,
    model: str,
    user_prompt: str,
    github_login: str,
    session_id: str | None = None,
    timeout: float = 20.0,
) -> str:
    """Run contributor list-wise selection via the OpenAI Agents SDK ``Runner``."""
    configure_litellm_tracing()
    sdk = _load_sdk()
    configure_sdk_tracing(sdk, config)
    sid = session_id or f"{AGENT_NAME}:role_matcher:{github_login}"
    agent = build_role_matcher_agent(
        sdk,
        model=model,
        session_id=sid,
        github_login=github_login,
    )
    result = run_agent_sync(agent, user_prompt, sdk=sdk, max_turns=2, timeout=timeout)
    return extract_final_output(result)


def build_weekly_summary_agent(
    sdk,
    *,
    model: str,
    session_id: str,
    pr_count: int,
):
    """Build the OpenAI Agents SDK ``Agent`` for weekly merged-PR title summarization."""
    metadata = build_sdk_trace_metadata(
        AGENT_NAME,
        session_id=session_id,
        extra={"pr_count": pr_count},
    )
    return build_agent(
        sdk,
        name="engagement_weekly_summary",
        instructions=WEEKLY_SUMMARY_INSTRUCTIONS,
        model=model,
        tools=(),
        temperature=0.2,
        max_tokens=700,
        metadata=metadata,
    )


def run_weekly_summary_agent(
    config: Config | None,
    *,
    model: str,
    user_prompt: str,
    pr_count: int,
    session_id: str | None = None,
    timeout: float = 20.0,
) -> str:
    """Run weekly PR title summarization via the OpenAI Agents SDK ``Runner``."""
    configure_litellm_tracing()
    sdk = _load_sdk()
    configure_sdk_tracing(sdk, config)
    sid = session_id or f"{AGENT_NAME}:weekly_summary:{pr_count}prs"
    agent = build_weekly_summary_agent(
        sdk,
        model=model,
        session_id=sid,
        pr_count=pr_count,
    )
    result = run_agent_sync(agent, user_prompt, sdk=sdk, max_turns=2, timeout=timeout)
    return extract_final_output(result)

TOOLS = (
    {
        "name": "enrich_github_profiles",
        "description": "Batch-enrich GitHub contributor profiles, commits, socials, and READMEs.",
    },
    {
        "name": "scan_message_evidence",
        "description": "Infer GitHub <-> Discord links from message history and PR-link posts.",
    },
    {
        "name": "match_contributors",
        "description": "Resolve GitHub PR authors to Discord guild members (deterministic + LLM).",
    },
    {
        "name": "sync_discord_roles",
        "description": "Grant or revoke tiered contributor roles in Discord (announcements gated by ROLES_ANNOUNCE_ENABLED).",
    },
    {
        "name": "summarize_weekly_merges",
        "description": "Turn merged PR titles into plain-English weekly shout-out descriptions.",
    },
    {
        "name": "post_weekly_summary",
        "description": "Post the weekly community merged-PR thank-you to Discord.",
    },
)


def run_role_matching(
    groups: list[dict],
    config: Config,
    store: Store,
    **kwargs,
):
    """Run contributor role matching inside the ``engagement_agent`` AGENT span."""
    from .matcher import match_community_contributors_with_diagnostics

    moment = kwargs.get("now") or datetime.now(UTC)
    repo = getattr(config, "github_repository", "") or "repo"
    with agent_span(
        AGENT_NAME,
        session_id=f"{AGENT_NAME}:role_matcher:{repo}:{moment.date().isoformat()}",
        input_value={"task": "role_matching", "repository": repo, "contributor_count": len(groups)},
        attributes={"engagement.task": "role_matching", "engagement.repository": repo},
        source_type="discord",
        source_title="Daily contributor role match",
    ) as span:
        result = match_community_contributors_with_diagnostics(groups, config, store, **kwargs)
        diagnostics = result[3]
        span.set_output(
            {
                "contributors": diagnostics.contributor_count,
                "members": diagnostics.member_count,
                "candidates": diagnostics.candidate_pair_count,
                "matched": diagnostics.matched_count,
                "skipped": diagnostics.skipped_count,
                "methods": dict(diagnostics.method_counts),
                "skip_reasons": dict(diagnostics.skip_reasons),
            }
        )
        return result


def summarize_weekly_prs(config: Config, groups: list[dict], **kwargs) -> dict[int, str]:
    """Summarize merged PR titles inside the ``engagement_agent`` AGENT span."""
    from .weekly import summarize_pr_titles

    pr_count = sum(len(g.get("pulls") or ()) for g in groups)
    with agent_span(
        AGENT_NAME,
        session_id=f"{AGENT_NAME}:weekly_summary:{pr_count}prs",
        input_value={"task": "weekly_summary", "pr_count": pr_count},
        attributes={"engagement.task": "weekly_summary", "weekly.pr_count": pr_count},
        source_type="discord",
        source_title="Weekly contributor summary",
    ) as span:
        summaries = summarize_pr_titles(config, groups, **kwargs)
        span.set_output({"summarized_count": len(summaries)})
        return summaries


def run_weekly_summary(config: Config, store: Store, **kwargs):
    """Check and post the weekly merged-PR community summary inside ``engagement_agent``."""
    from .weekly import post_weekly_if_due

    return post_weekly_if_due(config, store, **kwargs)


def run_daily_roles(config: Config, store: Store, **kwargs):
    """Run daily contributor role sync inside ``engagement_agent``."""
    from .roles_sync import run_daily_roles_if_due

    return run_daily_roles_if_due(config, store, **kwargs)


def run_grants_revalidation(config: Config, store: Store, **kwargs):
    """Revalidate existing contributor role grants inside ``engagement_agent``."""
    from .roles_sync import revalidate_all_grants_on_boot

    return revalidate_all_grants_on_boot(config, store, **kwargs)


def run_roles_backfill(config: Config, store: Store, **kwargs):
    """Run contributor roles backfill inside ``engagement_agent``."""
    from .roles_sync import run_roles_backfill as _run_roles_backfill

    moment = kwargs.get("now") or datetime.now(UTC)
    repo = getattr(config, "github_repository", "") or "repo"
    with agent_span(
        AGENT_NAME,
        session_id=f"{AGENT_NAME}:roles_backfill:{repo}:{moment.date().isoformat()}",
        input_value={"task": "roles_backfill", "repository": repo},
        attributes={"engagement.task": "roles_backfill", "engagement.repository": repo},
        source_type="discord",
        source_title="Contributor roles backfill",
    ) as span:
        result = _run_roles_backfill(config, store, **kwargs)
        span.set_output({"ran": result is not None})
        return result


__all__ = [
    "AGENT_NAME",
    "PROMPT",
    "ROLE_MATCHER_INSTRUCTIONS",
    "TOOLS",
    "WEEKLY_SUMMARY_INSTRUCTIONS",
    "build_role_matcher_agent",
    "build_weekly_summary_agent",
    "run_daily_roles",
    "run_grants_revalidation",
    "run_role_matcher_agent",
    "run_role_matching",
    "run_roles_backfill",
    "run_weekly_summary",
    "run_weekly_summary_agent",
    "summarize_weekly_prs",
]
