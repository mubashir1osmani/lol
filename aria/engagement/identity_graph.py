"""Depth-limited DFS contributor identity inference over a Discord->GitHub evidence graph.

Infers a Discord user's GitHub identity strictly from that user's own guild
messages, without DMs or public notifications.

Graph topology (max depth 4 by default):
    depth 0: ("discord_user", discord_user_id)
    depth 1: ("message", message_id)
    depth 2: ("github_url", canonical_url)  [resolved -> GitHubEntity]
    depth 3: ("github_user", github_login_lower)
    depth 4: ("profile_attr", attr_key) -> closing back-edge to ("discord_user", discord_user_id)

Every DFS branch carries a path-level ``visited`` set and stops at ``max_depth``
so cycles (including profile->repo->owner->profile or back-edges to the root
Discord user) terminate deterministically without re-traversal.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
import difflib
import logging
import re
from typing import Any
import unicodedata
from urllib.parse import urlsplit

from aria.core.api import (
    TransientAPIError,
    fetch_commit,
    fetch_gist,
    fetch_issue,
    fetch_pull_request,
    fetch_repository_info,
    fetch_user_profile,
    fetch_user_repos,
)
from aria.core.schedule import UTC, iso, parse_time

log = logging.getLogger(__name__)

DEFAULT_ACCEPT_THRESHOLD = 0.70
DEFAULT_MIN_CANDIDATE_SCORE = 0.15
DEFAULT_MAX_DEPTH = 4
DEFAULT_AMBIGUITY_MARGIN = 0.10
DEFAULT_CACHE_TTL_DAYS = 7
MAX_DFS_EXPANSIONS = 512

_KNOWN_BOT_LOGINS = frozenset({
    "dependabot",
    "dependabot[bot]",
    "dependabot-preview",
    "dependabot-preview[bot]",
    "renovate",
    "renovate[bot]",
    "github-actions",
    "github-actions[bot]",
    "codecov",
    "codecov[bot]",
    "cursor",
    "cursor[bot]",
    "greptile-apps",
    "greptile-apps[bot]",
    "veria-ai",
    "veria-ai[bot]",
    "coderabbitai",
    "coderabbitai[bot]",
    "vercel",
    "vercel[bot]",
    "netlify",
    "netlify[bot]",
    "pre-commit-ci",
    "pre-commit-ci[bot]",
    "allcontributors",
    "allcontributors[bot]",
    "web-flow",
    "copilot",
    "copilot-swe-agent",
    "copilot-swe-agent[bot]",
    "litellm-bot",
    "berriai-bot",
})

_GITHUB_RESERVED_PATHS = frozenset({
    "about", "actions", "apps", "blob", "codespaces", "collections", "commit",
    "commits", "compare", "copilot", "customer-stories", "discussions", "enterprise",
    "events", "explore", "features", "gist", "issues", "join", "login", "marketplace",
    "new", "notifications", "orgs", "packages", "pricing", "projects", "pull", "pulls",
    "raw", "readme", "releases", "search", "security", "settings", "sponsors", "team",
    "topics", "tree", "trending", "users", "wiki",
})

_STAFF_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
_STAFF_LOGIN_SUFFIXES = ("-berri", "-berriai", "_berri")
_DISCORD_SNOWFLAKE_RE = re.compile(r"^[1-9][0-9]{15,20}$")
_FIRST_PERSON_PROXIMITY_CHARS = 60

_IDENTITY_BACK_EDGES = frozenset({
    "back_edge:discord_id_in_profile",
    "back_edge:discord_handle_in_profile",
    "back_edge:exact_handle",
    "back_edge:near_handle",
    "back_edge:twitter_x_match",
    "back_edge:name_similarity",
    "back_edge:blog_domain_match",
})

_STAFF_VERIFIED_BACK_EDGES = frozenset({
    "back_edge:exact_handle",
    "back_edge:discord_id_in_profile",
    "back_edge:discord_handle_in_profile",
})

_LEGACY_IDENTITY_SIGNALS = frozenset({
    "legacy:exact_login",
    "legacy:exact_username",
    "legacy:exact_handle",
    "legacy:bio_discord",
    "legacy:discord_id_in_profile",
    "exact_login",
    "exact_username",
    "exact_handle",
    "bio_discord",
    "discord_id_in_profile",
    "social_discord_id",
    "bio_discord_id",
    "social_discord_handle",
    "bio_discord_handle",
})

_WEAK_LINK_PATH_SIGNALS = frozenset({
    "pr_authored_first_person",
    "pr_paste_neutral",
    "pr_third_party_asking",
    "issue_opened_first_person",
    "issue_paste_neutral",
    "issue_third_party_asking",
    "commit_authored_first_person",
    "commit_paste_neutral",
    "commit_third_party_asking",
    "pr_ownership",
    "pr_url_author",
    "pr_link",
    "issue_url_author",
    "pr_author",
    "pr_author_first_person",
    "pr_link_poster",
    "legacy:pr_author_first_person",
    "legacy:pr_link_poster",
})

# URL extractors (order matters: specific entity URLs before generic repo/profile URLs)
_GH_PR_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)\b",
    re.IGNORECASE,
)
_GH_ISSUE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/issues/([1-9][0-9]*)\b",
    re.IGNORECASE,
)
_GH_COMMIT_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/commit/([0-9a-fA-F]{7,40})\b",
    re.IGNORECASE,
)
_GH_GIST_RE = re.compile(
    r"(?:https?://)?gist\.github\.com/(?:([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)/)?([0-9a-fA-F]{8,64})\b",
    re.IGNORECASE,
)
_GH_PROFILE_OR_REPO_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)"
    r"(?:/([A-Za-z0-9_.-]+)(?:/([^\s)\]>,.;:!?'\"`#?]*))?)?(?=$|[\s)\]>,.;:!?'\"`#?])",
    re.IGNORECASE,
)
_GH_SELF_CLAIM_RE = re.compile(
    r"(?:"
    r"\bmy\s+(?:github|gh)(?:\s+(?:username|handle|account|profile|id))?\s*(?:is|:|=)\s*|"
    r"\b(?:github|gh)(?:\s+(?:username|handle|account|profile))\s*(?:is|:|=)\s*|"
    r"\b(?:github|gh)\s*[:=]\s*"
    r")@?([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)\b",
    re.IGNORECASE,
)
_GH_IM_ON_RE = re.compile(
    r"\bi(?:'m| am)\s+@?([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)\s+on\s+(?:github|gh)\b",
    re.IGNORECASE,
)

# Linguistic cues
_FIRST_PERSON_OWNERSHIP_RE = re.compile(
    r"\b(?:"
    r"my\s+(?:pr|pull\s+request|fix|issue|commit|patch|fork|repo|github|gh|branch|change|changes)|"
    r"i\s+(?:opened|made|raised|submitted|created|pushed|wrote|fixed|authored|filed|sent|merged)|"
    r"i've\s+(?:opened|made|raised|submitted|created|pushed|wrote|fixed|filed)|"
    r"i\s+have\s+(?:opened|made|raised|submitted|created|pushed|wrote|fixed|filed)|"
    r"(?:can|could)\s+(?:someone|anyone|you|maintainers?)\s+(?:please\s+)?(?:review|check|look\s+at|merge)\s+my\b|"
    r"(?:please|pls)\s+(?:review|check|take\s+a\s+look\s+at)\s+my\b|"
    r"here(?:'s| is)\s+my\s+(?:pr|pull\s+request|fix|issue|github|profile|fork|repo)|"
    r"just\s+(?:opened|pushed|submitted|created|filed)\s+(?:a|this|the)?\s*(?:pr|pull\s+request|fix|issue)"
    r")\b",
    re.IGNORECASE,
)
_THIRD_PARTY_ASKING_RE = re.compile(
    r"\b(?:"
    r"(?:anyone|anybody|someone)\s+know\s+(?:about|if|when|why|whether)|"
    r"(?:does|is|will|did)\s+this\s+(?:pr|pull\s+request|issue|fix|commit)|"
    r"what(?:'s| is)\s+the\s+status\s+(?:of|on)\b|"
    r"what\s+happened\s+to\b|"
    r"any\s+update(?:s)?\s+on\b|"
    r"(?:someone|somebody)\s+(?:else\s+)?(?:opened|filed|submitted|created)|"
    r"(?:saw|found|noticed|stumbled\s+(?:on|across))\s+(?:this|that)\s+(?:pr|issue|repo|commit)|"
    r"related\s+(?:pr|issue|to)\b|"
    r"(?:check\s+out|look\s+at)\s+(?:this|their|his|her)\b|"
    r"(?:their|his|her)\s+(?:pr|issue|repo|fork|github)"
    r")\b",
    re.IGNORECASE,
)

_DISCORD_USER_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:discord\.com|discordapp\.com)/users/([1-9][0-9]{15,20})\b",
    re.IGNORECASE,
)
_DISCORD_MENTION_RE = re.compile(r"<(?:@!?|@&|#)[0-9]{1,22}>")
_NON_IDENTITY_NOTE_PREFIXES = ("code_topic:", "conflicting_github_claims:", "multi_author_poster:")

_SIGNAL_DESCRIPTIONS: dict[str, str] = {
    "self_handle_claim": "Stated their GitHub username in a message",
    "github_handle_claim": "Stated their GitHub username in a message",
    "profile_url_first_person": "Pasted their own GitHub profile URL",
    "self_claim_profile_url": "Pasted their own GitHub profile URL",
    "profile_url_bare": "Pasted a GitHub profile URL",
    "profile_url_third_party": "Linked a GitHub profile URL in discussion",
    "github_profile_url": "Pasted a GitHub profile URL",
    "litellm_fork_url": "Linked their fork of BerriAI/litellm",
    "github_fork_url": "Linked their fork of BerriAI/litellm",
    "repo_url_first_person": "Linked their own GitHub repository",
    "repo_url_bare": "Linked a GitHub repository",
    "repo_url_third_party": "Linked a GitHub repository in discussion",
    "pr_authored_first_person": "Shared a pull request they authored (first-person)",
    "pr_ownership": "Shared a pull request they authored (first-person)",
    "pr_paste_neutral": "Linked a pull request authored by this GitHub user",
    "pr_url_author": "Linked a pull request authored by this GitHub user",
    "pr_link": "Linked a pull request authored by this GitHub user",
    "pr_third_party_asking": "Asked about a pull request authored by this GitHub user",
    "issue_opened_first_person": "Shared a GitHub issue they opened (first-person)",
    "issue_paste_neutral": "Linked a GitHub issue opened by this GitHub user",
    "issue_url_author": "Linked a GitHub issue opened by this GitHub user",
    "issue_third_party_asking": "Asked about a GitHub issue opened by this GitHub user",
    "commit_authored_first_person": "Shared a commit they authored (first-person)",
    "commit_paste_neutral": "Linked a commit authored by this GitHub user",
    "commit_third_party_asking": "Asked about a commit authored by this GitHub user",
    "gist_url_first_person": "Shared their own GitHub Gist",
    "gist_url_bare": "Linked a GitHub Gist",
    "gist_url_third_party": "Linked a GitHub Gist in discussion",
    "repeated_author_pastes": "Linked multiple distinct GitHub items by the same author",
    "multi_author_poster_penalty": "Posted links across 3+ different GitHub authors (penalty)",
    "back_edge:discord_id_in_profile": "GitHub profile lists this exact Discord user ID",
    "back_edge:discord_handle_in_profile": "GitHub profile mentions this Discord handle",
    "back_edge:exact_handle": "GitHub username matches Discord handle",
    "back_edge:near_handle": "GitHub username closely matches Discord handle",
    "back_edge:twitter_x_match": "GitHub X/Twitter handle matches Discord handle",
    "back_edge:name_similarity": "GitHub display name matches Discord display name",
    "back_edge:blog_domain_match": "GitHub website domain matches Discord handle",
    "back_edge:litellm_fork": "GitHub account has a fork of BerriAI/litellm",
    "verified_oauth": "Verified via GitHub OAuth account link",
    "manual_config_map": "Configured manually in GITHUB_DISCORD_MAP",
    "manual_override": "Linked manually by a maintainer",
    "manual": "Manually verified contributor mapping",
    "legacy_match": "Legacy match carried over from prior GitHub-Discord matcher",
    "legacy:exact_login": "Legacy match: GitHub username matched Discord username",
    "legacy:exact_username": "Legacy match: GitHub username matched Discord username",
    "legacy:exact_handle": "Legacy match: GitHub username matched Discord handle",
    "legacy:bio_discord": "Legacy match: Discord handle listed in GitHub profile",
    "legacy:discord_id_in_profile": "Legacy match: Discord ID listed in GitHub profile",
    "legacy:pr_author_first_person": "Legacy match: shared a pull request they authored in Discord",
    "legacy:pr_link_poster": "Legacy match: posted a GitHub PR link in Discord",
    "legacy:profile_url": "Legacy match: pasted their GitHub profile URL in Discord",
    "legacy:self_claim": "Legacy match: stated their GitHub username in Discord",
    "exact_login": "Legacy match: GitHub username matched Discord username",
    "exact_username": "Legacy match: GitHub username matched Discord username",
    "exact_handle": "Legacy match: GitHub username matched Discord handle",
    "bio_discord": "Legacy match: Discord handle listed in GitHub profile",
    "pr_author_first_person": "Legacy match: shared a pull request they authored in Discord",
    "pr_link_poster": "Legacy match: posted a GitHub PR link in Discord",
}


def strip_discord_mentions(text: str) -> str:
    """Remove Discord user, role, and channel mention tokens (e.g. ``<@123>``) from text."""
    if not text:
        return ""
    cleaned = _DISCORD_MENTION_RE.sub(" ", str(text))
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def is_non_identity_evidence(item: Any) -> bool:
    """Return True when an evidence entry is a non-identity topic/diagnostic note."""
    if isinstance(item, str):
        low = item.strip().lower()
        return (not low) or low.startswith(_NON_IDENTITY_NOTE_PREFIXES)
    if not isinstance(item, dict):
        return True
    sig = str(item.get("signal") or "").strip().lower()
    if sig.startswith(_NON_IDENTITY_NOTE_PREFIXES) or sig in {"code_topic", "note"}:
        return True
    text = str(item.get("snippet") or item.get("detail") or "").strip().lower()
    if text.startswith(_NON_IDENTITY_NOTE_PREFIXES):
        return True
    return False


def describe_evidence_signal(signal: str, *, url: str = "") -> str:
    """Return a plain-English description for an identity evidence signal."""
    raw = str(signal or "").strip()
    key = raw.lower()
    if key in _SIGNAL_DESCRIPTIONS:
        return _SIGNAL_DESCRIPTIONS[key]
    for prefix, desc in (
        ("github_handle_claim:", "Stated their GitHub username in a message"),
        ("github_profile_url:", "Pasted a GitHub profile URL"),
        ("github_fork_url:", "Linked their fork of BerriAI/litellm"),
        ("pr_ownership:", "Shared a pull request they authored (first-person)"),
        ("pr_link:", "Linked a pull request authored by this GitHub user"),
    ):
        if key.startswith(prefix):
            return desc
    if key.startswith("back_edge:"):
        tail = key.split(":", 1)[1].replace("_", " ").strip()
        return f"Profile cross-check: {tail}"
    if key.startswith("legacy:"):
        tail = key.split(":", 1)[1].replace("_", " ").strip()
        return f"Legacy match ({tail})" if tail else "Legacy match carried over from prior GitHub-Discord matcher"
    cleaned = raw.replace(":", " — ").replace("_", " ").strip()
    if cleaned:
        return cleaned[0].upper() + cleaned[1:]
    if url:
        return f"Linked {url}"
    return "Identity evidence"


def positive_evidence_weight(items: Any) -> float:
    """Return total positive score weight across valid identity evidence items."""
    if not isinstance(items, (list, tuple)):
        return 0.0
    total = 0.0
    for item in items:
        if not isinstance(item, dict) or is_non_identity_evidence(item):
            continue
        raw = item.get("score")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0.0:
            total += float(raw)
    return round(total, 4)


def filter_evidence_items(items: Any) -> list[dict[str, Any]]:
    """Drop non-identity topic notes and zero-weight evidence rows."""
    if not isinstance(items, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or is_non_identity_evidence(item):
            continue
        raw = item.get("score")
        score = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0
        if abs(score) < 1e-6:
            continue
        out.append(item)
    return out
_DISCORD_HANDLE_RE = re.compile(
    r"\b(?:discord|dc)\b(?:\s*(?:username|handle|tag|id|is))?\s*(?:[:=@|/\-]\s*|\s+)@?([A-Za-z0-9_.-]{2,32})(?:#[0-9]{4})?",
    re.IGNORECASE,
)
_TWITTER_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:twitter\.com|x\.com)/([A-Za-z0-9_]{1,30})(?:$|[/?#])",
    re.IGNORECASE,
)
_GENERIC_BLOG_HOSTS = frozenset({
    "github.com", "gist.github.com", "gitlab.com", "twitter.com", "x.com",
    "linkedin.com", "medium.com", "dev.to", "substack.com", "youtube.com",
    "discord.com", "discord.gg", "vercel.app", "netlify.app", "github.io",
})
_IGNORED_DISCORD_WORDS = frozenset({
    "server", "invite", "channel", "community", "guild", "bot", "link", "here", "join",
    "https", "http", "com", "gg", "org", "net", "io",
})


def _fold_ascii(text: str) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_handle(text: str) -> str:
    """Lowercase alphanumeric handle normalization for exact/near handle comparisons."""
    folded = _fold_ascii((text or "").strip().lower())
    return re.sub(r"[^a-z0-9]+", "", folded)


def normalize_name_tokens(text: str) -> list[str]:
    folded = _fold_ascii((text or "").strip().lower())
    return [tok for tok in re.split(r"[^a-z0-9]+", folded) if len(tok) >= 2]


def is_bot_github_user(login: str, user_type: str = "") -> bool:
    low = (login or "").strip().lower()
    if not low:
        return True
    if (user_type or "").strip().lower() == "bot":
        return True
    if low.endswith(("[bot]", "-bot")) or low in _KNOWN_BOT_LOGINS:
        return True
    return False


def is_staff_login(
    login: str,
    assoc: str = "",
    *,
    maintainer_logins: Iterable[str] = (),
    org_members: Iterable[str] = (),
    store: Any = None,
) -> bool:
    """Return True when ``login``/``assoc`` belongs to BerriAI staff or repo maintainers."""
    assoc_upper = (assoc or "").strip().upper()
    if assoc_upper in _STAFF_ASSOCIATIONS:
        return True
    low = (login or "").strip().lower()
    if not low:
        return False
    if low.endswith(_STAFF_LOGIN_SUFFIXES) or low == "berriai":
        return True
    if maintainer_logins:
        for item in maintainer_logins:
            if isinstance(item, str) and item.strip().lower() == low:
                return True
    if org_members:
        for item in org_members:
            if isinstance(item, str) and item.strip().lower() == low:
                return True
    if store is not None and hasattr(store, "get_contributor_by_github_login"):
        try:
            row = store.get_contributor_by_github_login(low)
        except Exception:
            row = None
        if isinstance(row, dict) and bool(row.get("is_maintainer_or_staff")):
            return True
    return False


def inferred_mapping_violation_reason(
    evidence: Any,
    *,
    github_login: str = "",
    assoc: str = "",
    is_staff_flag: bool = False,
    pr_count: int = 0,
    maintainer_logins: Iterable[str] = (),
    org_members: Iterable[str] = (),
    store: Any = None,
) -> str | None:
    """Return a violation code if a stored ``inferred`` mapping fails staff or weak-evidence gates."""
    ev_items = filter_evidence_items(evidence)
    signals = [str(ev.get("signal") or "").strip().lower() for ev in ev_items]

    staff = bool(is_staff_flag) or is_staff_login(
        github_login,
        assoc,
        maintainer_logins=maintainer_logins,
        org_members=org_members,
        store=store,
    )
    if staff:
        has_explicit_self = any(
            sig in {"self_handle_claim", "profile_url_first_person"} for sig in signals
        )
        has_staff_verified = any(sig in _STAFF_VERIFIED_BACK_EDGES for sig in signals)
        if not (has_explicit_self and has_staff_verified):
            return "staff_login"

    if positive_evidence_weight(ev_items) <= 0.0:
        return "no_positive_evidence"

    has_identity_corroboration = any(
        sig in _IDENTITY_BACK_EDGES or sig in _LEGACY_IDENTITY_SIGNALS
        for sig in signals
    )
    if has_identity_corroboration:
        return None

    if int(pr_count or 0) >= 50:
        return "weak_evidence_high_pr_author"

    path_items = [
        ev
        for ev in ev_items
        if not str(ev.get("signal") or "").strip().lower().startswith("back_edge:")
        and str(ev.get("signal") or "").strip().lower()
        not in {"repeated_author_pastes", "multi_author_poster_penalty"}
    ]
    if not path_items:
        return "weak_evidence_no_path_signal"

    def _is_weak_link_sig(sig: str) -> bool:
        return (
            sig in _WEAK_LINK_PATH_SIGNALS
            or sig.startswith(("pr_link:", "pr_ownership:"))
        )

    if all(_is_weak_link_sig(str(ev.get("signal") or "").strip().lower()) for ev in path_items):
        entity_keys: set[str] = set()
        for idx, ev in enumerate(path_items):
            ek = str(ev.get("entity_key") or "").strip().lower()
            if not ek:
                ek = str(ev.get("url") or "").strip().lower()
            if not ek:
                path_steps = ev.get("path")
                if isinstance(path_steps, (list, tuple)):
                    for step in path_steps:
                        if isinstance(step, str) and step.startswith("url:"):
                            ek = step[4:].strip().lower()
                            break
            if not ek:
                ek = f"item:{idx}"
            entity_keys.add(ek)
        distinct_entities = len(entity_keys)
        for ev in ev_items:
            if str(ev.get("signal") or "").strip().lower() == "repeated_author_pastes":
                path_steps = ev.get("path")
                if isinstance(path_steps, (list, tuple)):
                    for step in path_steps:
                        if isinstance(step, str) and step.startswith("repeated_entities:"):
                            try:
                                distinct_entities = max(distinct_entities, int(step.split(":", 1)[1]))
                            except ValueError:
                                pass
        if distinct_entities <= 2:
            return "weak_evidence_uncorroborated_links"

    return None


def has_github_signal(text: str, embeds: list[dict] | None = None) -> bool:
    """Cheap pre-filter: True when a Discord message mentions any GitHub URL or handle claim."""
    parts = [text or ""]
    for emb in embeds or ():
        if isinstance(emb, dict):
            for key in ("url", "title", "description"):
                val = str(emb.get(key) or "")
                if val:
                    parts.append(val)
    combined = "\n".join(parts)
    if not combined:
        return False
    low = combined.lower()
    if "github.com" in low or "gist.github.com" in low:
        return True
    return bool(_GH_SELF_CLAIM_RE.search(combined) or _GH_IM_ON_RE.search(combined))


@dataclass(frozen=True)
class DiscordUserNode:
    discord_user_id: str
    username: str = ""
    display_name: str = ""
    nick: str = ""


@dataclass(frozen=True)
class MessageNode:
    message_id: str
    content: str
    channel_id: str = ""
    timestamp: str = ""
    is_reply: bool = False
    embeds: tuple[dict[str, Any], ...] = ()
    message_url: str = ""
    synthetic_pr_link: bool = False


@dataclass(frozen=True)
class ExtractedGitHubRef:
    kind: str  # "pr" | "issue" | "commit" | "profile" | "repo" | "gist" | "self_claim"
    canonical_key: str
    url: str
    owner: str = ""
    repo: str = ""
    number: int | None = None
    sha: str = ""
    gist_id: str = ""
    span_start: int | None = None
    span_end: int | None = None


@dataclass(frozen=True)
class GitHubEntityInfo:
    kind: str
    entity_key: str
    author_login: str = ""
    author_id: int | None = None
    author_type: str = "User"
    author_association: str = ""
    committer_login: str = ""
    committer_id: int | None = None
    comments_count: int = 0
    participants_count: int = 0
    is_fork: bool = False
    parent_repo: str = ""
    linked_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class GitHubUserNode:
    login: str
    github_id: int | None = None
    user_type: str = "User"
    name: str = ""
    bio: str = ""
    blog: str = ""
    twitter_username: str = ""
    company: str = ""
    email: str = ""
    social_accounts: tuple[dict[str, str], ...] = ()
    repos: tuple[dict[str, Any], ...] = ()
    author_association: str = ""
    linked_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class PathEvidence:
    github_login: str
    github_id: int | None
    path: tuple[str, ...]
    signal: str
    score: float
    depth: int
    message_id: str = ""
    entity_key: str = ""
    url: str = ""
    message_url: str = ""
    snippet: str = ""
    modifiers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "github_login": self.github_login,
            "github_id": self.github_id,
            "path": list(self.path),
            "signal": self.signal,
            "description": describe_evidence_signal(self.signal, url=self.url),
            "score": round(self.score, 4),
            "depth": self.depth,
            "message_id": self.message_id,
            "entity_key": self.entity_key,
            "url": self.url,
            "message_url": self.message_url,
            "snippet": self.snippet[:160],
            "modifiers": list(self.modifiers),
        }


@dataclass(frozen=True)
class CandidateScore:
    github_login: str
    github_id: int | None
    score: float
    evidence: tuple[dict[str, Any], ...]
    back_edges: tuple[str, ...] = ()
    distinct_entities: int = 0
    is_bot: bool = False
    is_maintainer: bool = False


@dataclass(frozen=True)
class InferenceResult:
    discord_user_id: str
    accepted_login: str | None
    accepted_github_id: int | None
    accepted_score: float
    accepted_evidence: tuple[dict[str, Any], ...]
    candidates: tuple[CandidateScore, ...]
    paths_explored: int
    cycles_pruned: int
    ambiguous: bool = False
    urls_found: tuple[dict[str, str], ...] = ()


def extract_github_refs(
    text: str,
    *,
    embeds: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    tracked_repository: str = "BerriAI/litellm",
) -> list[ExtractedGitHubRef]:
    """Extract all GitHub URLs (PRs, issues, commits, profiles, repos, gists) and self-claims."""
    raw_text = text or ""
    parts: list[str] = []
    if raw_text:
        parts.append(raw_text)
    for embed in embeds or ():
        if isinstance(embed, dict):
            for key in ("url", "title", "description"):
                val = str(embed.get(key) or "").strip()
                if val:
                    parts.append(val)
    combined = "\n".join(parts)
    if not combined.strip():
        return []
    text_len = len(raw_text)

    tracked_org = tracked_repository.split("/", 1)[0].strip().lower() if "/" in tracked_repository else ""
    refs: list[ExtractedGitHubRef] = []
    seen_keys: set[str] = set()
    # Track spans already consumed by specific PR/issue/commit URLs so generic repo matcher doesn't double-count.
    specific_spans: list[tuple[int, int]] = []

    def _span_in_text(start: int, end: int) -> tuple[int | None, int | None]:
        if raw_text and start >= 0 and end <= text_len:
            return start, end
        return None, None

    def _add(ref: ExtractedGitHubRef) -> None:
        if ref.canonical_key not in seen_keys:
            seen_keys.add(ref.canonical_key)
            refs.append(ref)

    # 1. Self-handle claims ("my github is @alice", "I'm alice on github") — strip Discord mentions first
    # so `<@123456>` tokens can never be mistaken for a handle or attributed to the mentioned user.
    mention_free = strip_discord_mentions(combined)
    for pat in (_GH_SELF_CLAIM_RE, _GH_IM_ON_RE):
        for m in pat.finditer(mention_free):
            login = m.group(1).strip()
            low = login.lower()
            if low and low not in _GITHUB_RESERVED_PATHS and low != tracked_org:
                _add(ExtractedGitHubRef(
                    kind="self_claim",
                    canonical_key=f"self_claim:{low}",
                    url=f"https://github.com/{login}",
                    owner=login,
                ))

    # 2. PRs
    for m in _GH_PR_RE.finditer(combined):
        specific_spans.append(m.span())
        owner, repo, num_s = m.group(1), m.group(2), m.group(3)
        num = int(num_s)
        s_start, s_end = _span_in_text(*m.span())
        _add(ExtractedGitHubRef(
            kind="pr",
            canonical_key=f"pr:{owner.lower()}/{repo.lower()}#{num}",
            url=f"https://github.com/{owner}/{repo}/pull/{num}",
            owner=owner,
            repo=repo,
            number=num,
            span_start=s_start,
            span_end=s_end,
        ))

    # 3. Issues
    for m in _GH_ISSUE_RE.finditer(combined):
        specific_spans.append(m.span())
        owner, repo, num_s = m.group(1), m.group(2), m.group(3)
        num = int(num_s)
        s_start, s_end = _span_in_text(*m.span())
        _add(ExtractedGitHubRef(
            kind="issue",
            canonical_key=f"issue:{owner.lower()}/{repo.lower()}#{num}",
            url=f"https://github.com/{owner}/{repo}/issues/{num}",
            owner=owner,
            repo=repo,
            number=num,
            span_start=s_start,
            span_end=s_end,
        ))

    # 4. Commits
    for m in _GH_COMMIT_RE.finditer(combined):
        specific_spans.append(m.span())
        owner, repo, sha = m.group(1), m.group(2), m.group(3).lower()
        s_start, s_end = _span_in_text(*m.span())
        _add(ExtractedGitHubRef(
            kind="commit",
            canonical_key=f"commit:{owner.lower()}/{repo.lower()}@{sha}",
            url=f"https://github.com/{owner}/{repo}/commit/{sha}",
            owner=owner,
            repo=repo,
            sha=sha,
            span_start=s_start,
            span_end=s_end,
        ))

    # 5. Gists
    for m in _GH_GIST_RE.finditer(combined):
        specific_spans.append(m.span())
        owner = (m.group(1) or "").strip()
        gist_id = m.group(2).strip().lower()
        s_start, s_end = _span_in_text(*m.span())
        _add(ExtractedGitHubRef(
            kind="gist",
            canonical_key=f"gist:{gist_id}",
            url=f"https://gist.github.com/{owner}/{gist_id}" if owner else f"https://gist.github.com/{gist_id}",
            owner=owner,
            gist_id=gist_id,
            span_start=s_start,
            span_end=s_end,
        ))

    # 6. Profile and Repo URLs (excluding spans already matched as PR/issue/commit/gist)
    def _overlaps_specific(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in specific_spans)

    for m in _GH_PROFILE_OR_REPO_RE.finditer(combined):
        if _overlaps_specific(*m.span()):
            continue
        owner = m.group(1).strip()
        repo = (m.group(2) or "").strip()
        low_owner = owner.lower()
        if not low_owner or low_owner in _GITHUB_RESERVED_PATHS:
            continue
        s_start, s_end = _span_in_text(*m.span())
        if not repo:
            if low_owner == tracked_org:
                continue
            _add(ExtractedGitHubRef(
                kind="profile",
                canonical_key=f"profile:{low_owner}",
                url=f"https://github.com/{owner}",
                owner=owner,
                span_start=s_start,
                span_end=s_end,
            ))
        else:
            # Ignore non-repo root pages like github.com/BerriAI/litellm when user links the main repo itself
            if f"{low_owner}/{repo.lower()}" == tracked_repository.strip().lower():
                continue
            if low_owner == tracked_org:
                continue
            _add(ExtractedGitHubRef(
                kind="repo",
                canonical_key=f"repo:{low_owner}/{repo.lower()}",
                url=f"https://github.com/{owner}/{repo}",
                owner=owner,
                repo=repo,
                span_start=s_start,
                span_end=s_end,
            ))

    return refs


def _mask_discord_mentions(text: str) -> str:
    """Replace Discord mention tokens with same-length spaces to preserve character offsets."""
    if not text:
        return ""
    return _DISCORD_MENTION_RE.sub(lambda m: " " * len(m.group(0)), str(text))


def _classify_message_tone(content: str) -> tuple[bool, bool]:
    """Return ``(first_person_ownership, third_party_asking)`` for a message body."""
    text = strip_discord_mentions(content or "").strip()
    if not text:
        return False, False
    has_ownership = bool(_FIRST_PERSON_OWNERSHIP_RE.search(text))
    if has_ownership:
        return True, False
    has_third_party = bool(_THIRD_PARTY_ASKING_RE.search(text))
    # A question mark without any first-person ownership cues is a weak/third-party ask.
    if not has_third_party and "?" in text:
        has_third_party = True
    return False, has_third_party


def _classify_ref_tone(
    content: str,
    ref: ExtractedGitHubRef,
    *,
    total_github_links: int,
    synthetic_pr_link: bool = False,
    proximity_chars: int = _FIRST_PERSON_PROXIMITY_CHARS,
) -> tuple[bool, bool]:
    """Return ``(first_person_ownership, third_party_asking)`` scoped to one extracted ref."""
    masked = _mask_discord_mentions(content or "")
    stripped = masked.strip()
    if not stripped:
        return False, False

    if not synthetic_pr_link:
        matches = list(_FIRST_PERSON_OWNERSHIP_RE.finditer(masked))
        if matches:
            if total_github_links == 1:
                return True, False
            if ref.span_start is not None and ref.span_end is not None:
                for m in matches:
                    if m.end() <= ref.span_start:
                        dist = ref.span_start - m.end()
                    elif ref.span_end <= m.start():
                        dist = m.start() - ref.span_end
                    else:
                        dist = 0
                    if dist <= proximity_chars:
                        return True, False

    has_third_party = bool(_THIRD_PARTY_ASKING_RE.search(stripped))
    if not has_third_party and "?" in stripped:
        has_third_party = True
    return False, has_third_party


def _extract_profile_discord_signals(user: GitHubUserNode) -> tuple[set[str], set[str]]:
    """Extract explicit Discord user IDs and Discord handles from a GitHub user's profile."""
    ids: set[str] = set()
    handles: set[str] = set()
    texts = [user.bio or "", user.blog or ""]
    for acct in user.social_accounts or ():
        if isinstance(acct, dict):
            provider = str(acct.get("provider") or "").strip().lower()
            url = str(acct.get("url") or "").strip()
            if url:
                texts.append(url)
                if provider == "discord":
                    for m in _DISCORD_USER_URL_RE.finditer(url):
                        ids.add(m.group(1))
                    tail = url.rstrip("/").rsplit("/", 1)[-1].lstrip("@")
                    if tail and tail.lower() not in _IGNORED_DISCORD_WORDS:
                        handles.add(tail.lower())
    for txt in texts:
        if not txt:
            continue
        for m in _DISCORD_USER_URL_RE.finditer(txt):
            ids.add(m.group(1))
        for m in _DISCORD_HANDLE_RE.finditer(txt):
            cand = m.group(1).strip().lower()
            if cand and cand not in _IGNORED_DISCORD_WORDS:
                if _DISCORD_SNOWFLAKE_RE.fullmatch(cand):
                    ids.add(cand)
                handles.add(cand)
    return ids, handles


def _extract_profile_twitter_handles(user: GitHubUserNode) -> set[str]:
    handles: set[str] = set()
    if user.twitter_username and user.twitter_username.strip():
        handles.add(user.twitter_username.strip().lstrip("@").lower())
    texts = [user.bio or "", user.blog or ""]
    for acct in user.social_accounts or ():
        if isinstance(acct, dict):
            url = str(acct.get("url") or "").strip()
            if url:
                texts.append(url)
    for txt in texts:
        for m in _TWITTER_URL_RE.finditer(txt):
            h = m.group(1).strip().lower()
            if h and h not in {"home", "share", "intent", "search", "explore", "i"}:
                handles.add(h)
    return handles


def _extract_blog_stem(blog: str) -> str:
    raw = (blog or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    host = (urlsplit(raw).hostname or "").strip().lower()
    if host.startswith("www."):
        host = host[4:]
    if not host or host in _GENERIC_BLOG_HOSTS or any(host.endswith("." + h) for h in _GENERIC_BLOG_HOSTS):
        return ""
    stem = host.split(".", 1)[0]
    norm = normalize_handle(stem)
    return norm if len(norm) >= 4 else ""


def _evaluate_back_edges(
    discord_user: DiscordUserNode,
    gh_user: GitHubUserNode,
    *,
    tracked_repository: str = "BerriAI/litellm",
) -> list[tuple[str, float]]:
    """Evaluate depth-4 back-edges from a GitHub user's linked info back to the Discord user."""
    edges: list[tuple[str, float]] = []
    discord_handles_raw = [
        cleaned
        for h in (discord_user.username, discord_user.display_name, discord_user.nick)
        if (cleaned := strip_discord_mentions(h or "").strip())
    ]
    discord_norms = {normalize_handle(h) for h in discord_handles_raw if len(normalize_handle(h)) >= 3}
    discord_lower = {h.lower() for h in discord_handles_raw}

    # 1. Explicit Discord ID or handle in GitHub profile/bio/socials
    profile_ids, profile_handles = _extract_profile_discord_signals(gh_user)
    if discord_user.discord_user_id and discord_user.discord_user_id in profile_ids:
        edges.append(("back_edge:discord_id_in_profile", 0.50))
    else:
        norm_profile_handles = {normalize_handle(h) for h in profile_handles if len(normalize_handle(h)) >= 3}
        if (profile_handles & discord_lower) or (norm_profile_handles & discord_norms):
            edges.append(("back_edge:discord_handle_in_profile", 0.40))

    # 2. GitHub login == or near-equals Discord username / display name
    gh_norm = normalize_handle(gh_user.login)
    if gh_norm and len(gh_norm) >= 3:
        if gh_norm in discord_norms:
            edges.append(("back_edge:exact_handle", 0.38))
        else:
            best_sim = 0.0
            for dnorm in discord_norms:
                ratio = difflib.SequenceMatcher(None, gh_norm, dnorm).ratio()
                if len(gh_norm) >= 4 and len(dnorm) >= 4 and (gh_norm in dnorm or dnorm in gh_norm):
                    ratio = max(ratio, 0.82)
                if ratio > best_sim:
                    best_sim = ratio
            if best_sim >= 0.78:
                edges.append(("back_edge:near_handle", 0.22))

    # 3. GitHub X/Twitter handle matches Discord username/display name
    tw_handles = _extract_profile_twitter_handles(gh_user)
    tw_norms = {normalize_handle(h) for h in tw_handles if len(normalize_handle(h)) >= 3}
    if tw_norms and (tw_norms & discord_norms):
        edges.append(("back_edge:twitter_x_match", 0.25))

    # 4. GitHub profile display name similarity to Discord display_name/nick/username
    if gh_user.name and gh_user.name.strip():
        gh_name_norm = normalize_handle(gh_user.name)
        gh_name_tokens = set(normalize_name_tokens(gh_user.name))
        matched_name = False
        if len(gh_name_norm) >= 4:
            for d_raw in discord_handles_raw:
                d_norm = normalize_handle(d_raw)
                if len(d_norm) < 4:
                    continue
                if gh_name_norm == d_norm or difflib.SequenceMatcher(None, gh_name_norm, d_norm).ratio() >= 0.82:
                    matched_name = True
                    break
                d_tokens = set(normalize_name_tokens(d_raw))
                if len(gh_name_tokens) >= 2 and gh_name_tokens == d_tokens:
                    matched_name = True
                    break
        if matched_name:
            edges.append(("back_edge:name_similarity", 0.18))

    # 5. Personal blog domain matches Discord handle
    blog_stem = _extract_blog_stem(gh_user.blog)
    if blog_stem and blog_stem in discord_norms:
        edges.append(("back_edge:blog_domain_match", 0.15))

    # 6. Fork of tracked repo (e.g. BerriAI/litellm) in user's repos
    tracked_low = (tracked_repository or "BerriAI/litellm").strip().lower()
    tracked_name = tracked_low.split("/", 1)[-1]
    has_fork = False
    for repo in gh_user.repos or ():
        if not isinstance(repo, dict):
            continue
        r_name = str(repo.get("name") or "").strip().lower()
        is_fork = bool(repo.get("fork"))
        raw_parent = repo.get("parent")
        if isinstance(raw_parent, dict):
            parent_full = str(raw_parent.get("full_name") or "").strip().lower()
        elif isinstance(raw_parent, str):
            parent_full = raw_parent.strip().lower()
        else:
            parent_full = str(repo.get("parent_full_name") or "").strip().lower()
        if parent_full == tracked_low or (is_fork and r_name == tracked_name):
            has_fork = True
            break
    if has_fork:
        edges.append(("back_edge:litellm_fork", 0.10))

    return edges


class CachedGitHubEvidenceResolver:
    """Read-only, SQLite-cached, rate-limit paced GitHub entity/user resolver for DFS."""

    def __init__(
        self,
        *,
        store: Any = None,
        github_token: str | None = None,
        tracked_repository: str = "BerriAI/litellm",
        cache_ttl_days: int = DEFAULT_CACHE_TTL_DAYS,
        now_fn: Callable[[], datetime] | None = None,
        allow_network: bool = True,
        pr_fetcher=None,
        issue_fetcher=None,
        commit_fetcher=None,
        repo_fetcher=None,
        user_fetcher=None,
        user_repos_fetcher=None,
        gist_fetcher=None,
    ) -> None:
        self.store = store
        self.github_token = github_token
        self.tracked_repository = tracked_repository
        self.cache_ttl = timedelta(days=max(1, int(cache_ttl_days)))
        self._now = now_fn or (lambda: datetime.now(UTC))
        self.allow_network = allow_network
        self._pr_fetcher = pr_fetcher or fetch_pull_request
        self._issue_fetcher = issue_fetcher or fetch_issue
        self._commit_fetcher = commit_fetcher or fetch_commit
        self._repo_fetcher = repo_fetcher or fetch_repository_info
        self._user_fetcher = user_fetcher or fetch_user_profile
        self._user_repos_fetcher = user_repos_fetcher or fetch_user_repos
        self._gist_fetcher = gist_fetcher or fetch_gist
        self._mem_entities: dict[str, GitHubEntityInfo | None] = {}
        self._mem_users: dict[str, GitHubUserNode | None] = {}

    def _cache_get(self, key: str) -> Any | None:
        if self.store is None or not hasattr(self.store, "get_github_entity_cache"):
            return None
        entry = self.store.get_github_entity_cache(key)
        if entry is None:
            return None
        payload, fetched_at = entry
        if fetched_at:
            try:
                ts = parse_time(fetched_at)
                if (self._now() - ts) > self.cache_ttl:
                    return None
            except Exception:
                return None
        return payload

    def _cache_put(self, key: str, payload: Any) -> None:
        if self.store is None or not hasattr(self.store, "save_github_entity_cache"):
            return
        try:
            self.store.save_github_entity_cache(key, payload, iso(self._now()))
        except Exception:
            log.debug("Could not write github_entity_cache key=%s", key, exc_info=True)

    def _lookup_local_staff_association(self, login: str, fallback_assoc: str = "") -> str:
        if fallback_assoc and fallback_assoc.strip():
            return fallback_assoc.strip().upper()
        clean = (login or "").strip().lower()
        if not clean or self.store is None:
            return ""
        if hasattr(self.store, "get_contributor_by_github_login"):
            try:
                row = self.store.get_contributor_by_github_login(clean)
            except Exception:
                row = None
            if isinstance(row, dict) and bool(row.get("is_maintainer_or_staff")):
                return "MEMBER"
        return ""

    def resolve_entity(self, ref: ExtractedGitHubRef) -> GitHubEntityInfo | None:
        if ref.canonical_key in self._mem_entities:
            return self._mem_entities[ref.canonical_key]

        entity: GitHubEntityInfo | None = None
        if ref.kind in {"profile", "self_claim"}:
            entity = GitHubEntityInfo(
                kind=ref.kind,
                entity_key=ref.canonical_key,
                author_login=ref.owner,
                author_association=self._lookup_local_staff_association(ref.owner),
            )
            self._mem_entities[ref.canonical_key] = entity
            return entity

        cached = self._cache_get(f"entity:{ref.canonical_key}")
        cached_assoc = str(cached.get("author_association") or "") if isinstance(cached, dict) else ""

        # Fast path: check local merged_pull_requests / contributor_prs tables for tracked-repo PRs.
        if (
            ref.kind == "pr"
            and ref.number is not None
            and self.store is not None
            and f"{ref.owner}/{ref.repo}".lower() == self.tracked_repository.lower()
        ):
            row = None
            if hasattr(self.store, "get_pull"):
                try:
                    row = self.store.get_pull(self.tracked_repository, ref.number)
                except Exception:
                    row = None
            if row and row.get("github_login"):
                a_login = str(row["github_login"])
                assoc = self._lookup_local_staff_association(a_login, cached_assoc)
                entity = GitHubEntityInfo(
                    kind="pr",
                    entity_key=ref.canonical_key,
                    author_login=a_login,
                    author_id=int(row["github_user_id"]) if row.get("github_user_id") else None,
                    author_type="User",
                    author_association=assoc,
                )
                self._mem_entities[ref.canonical_key] = entity
                return entity
            if hasattr(self.store, "get_contributor_pr_author"):
                try:
                    pr_author = self.store.get_contributor_pr_author(self.tracked_repository, ref.number)
                except Exception:
                    pr_author = None
                if pr_author and pr_author.get("github_login"):
                    a_login = str(pr_author["github_login"])
                    assoc = cached_assoc or (
                        "MEMBER" if pr_author.get("is_maintainer_or_staff") else self._lookup_local_staff_association(a_login)
                    )
                    entity = GitHubEntityInfo(
                        kind="pr",
                        entity_key=ref.canonical_key,
                        author_login=a_login,
                        author_id=int(pr_author["github_id"]) if pr_author.get("github_id") else None,
                        author_type="User",
                        author_association=assoc,
                    )
                    self._mem_entities[ref.canonical_key] = entity
                    return entity

        if isinstance(cached, dict):
            entity = self._entity_from_dict(ref, cached)
            if not entity.author_association and entity.author_login:
                local_assoc = self._lookup_local_staff_association(entity.author_login)
                if local_assoc:
                    entity = GitHubEntityInfo(
                        kind=entity.kind,
                        entity_key=entity.entity_key,
                        author_login=entity.author_login,
                        author_id=entity.author_id,
                        author_type=entity.author_type,
                        author_association=local_assoc,
                        committer_login=entity.committer_login,
                        committer_id=entity.committer_id,
                        comments_count=entity.comments_count,
                        participants_count=entity.participants_count,
                        is_fork=entity.is_fork,
                        parent_repo=entity.parent_repo,
                        linked_urls=entity.linked_urls,
                    )
            self._mem_entities[ref.canonical_key] = entity
            return entity

        if not self.allow_network:
            self._mem_entities[ref.canonical_key] = None
            return None

        raw: dict[str, Any] | None = None
        try:
            if ref.kind == "pr" and ref.number is not None:
                raw = self._pr_fetcher(f"{ref.owner}/{ref.repo}", ref.number, self.github_token)
            elif ref.kind == "issue" and ref.number is not None:
                raw = self._issue_fetcher(f"{ref.owner}/{ref.repo}", ref.number, self.github_token)
            elif ref.kind == "commit" and ref.sha:
                raw = self._commit_fetcher(f"{ref.owner}/{ref.repo}", ref.sha, self.github_token)
            elif ref.kind == "repo" and ref.owner and ref.repo:
                raw = self._repo_fetcher(f"{ref.owner}/{ref.repo}", self.github_token)
            elif ref.kind == "gist" and ref.gist_id:
                raw = self._gist_fetcher(ref.gist_id, self.github_token)
        except (TransientAPIError, RuntimeError, ValueError) as err:
            log.debug("GitHub entity resolution failed for %s: %s", ref.canonical_key, err)
            self._mem_entities[ref.canonical_key] = None
            return None

        if isinstance(raw, dict):
            compact = self._compact_entity_payload(ref, raw)
            self._cache_put(f"entity:{ref.canonical_key}", compact)
            entity = self._entity_from_dict(ref, compact)

        self._mem_entities[ref.canonical_key] = entity
        return entity

    @staticmethod
    def _compact_entity_payload(ref: ExtractedGitHubRef, raw: dict[str, Any]) -> dict[str, Any]:
        if ref.kind in {"pr", "issue"}:
            user = raw.get("user") if isinstance(raw.get("user"), dict) else {}
            return {
                "author_login": str(user.get("login") or ""),
                "author_id": user.get("id") if isinstance(user.get("id"), int) else None,
                "author_type": str(user.get("type") or "User"),
                "author_association": str(raw.get("author_association") or ""),
                "comments_count": int(raw.get("comments") or 0),
                "participants_count": int(raw.get("participants_count") or 0),
            }
        if ref.kind == "commit":
            author = raw.get("author") if isinstance(raw.get("author"), dict) else {}
            committer = raw.get("committer") if isinstance(raw.get("committer"), dict) else {}
            return {
                "author_login": str(author.get("login") or ""),
                "author_id": author.get("id") if isinstance(author.get("id"), int) else None,
                "author_type": str(author.get("type") or "User"),
                "committer_login": str(committer.get("login") or ""),
                "committer_id": committer.get("id") if isinstance(committer.get("id"), int) else None,
            }
        if ref.kind == "repo":
            owner = raw.get("owner") if isinstance(raw.get("owner"), dict) else {}
            parent = raw.get("parent") if isinstance(raw.get("parent"), dict) else {}
            return {
                "author_login": str(owner.get("login") or ref.owner),
                "author_id": owner.get("id") if isinstance(owner.get("id"), int) else None,
                "author_type": str(owner.get("type") or "User"),
                "is_fork": bool(raw.get("fork")),
                "parent_repo": str(parent.get("full_name") or ""),
            }
        if ref.kind == "gist":
            owner = raw.get("owner") if isinstance(raw.get("owner"), dict) else {}
            return {
                "author_login": str(owner.get("login") or ref.owner),
                "author_id": owner.get("id") if isinstance(owner.get("id"), int) else None,
                "author_type": str(owner.get("type") or "User"),
            }
        return {}

    @staticmethod
    def _entity_from_dict(ref: ExtractedGitHubRef, data: dict[str, Any]) -> GitHubEntityInfo:
        return GitHubEntityInfo(
            kind=ref.kind,
            entity_key=ref.canonical_key,
            author_login=str(data.get("author_login") or ""),
            author_id=data.get("author_id") if isinstance(data.get("author_id"), int) else None,
            author_type=str(data.get("author_type") or "User"),
            author_association=str(data.get("author_association") or ""),
            committer_login=str(data.get("committer_login") or ""),
            committer_id=data.get("committer_id") if isinstance(data.get("committer_id"), int) else None,
            comments_count=int(data.get("comments_count") or 0),
            participants_count=int(data.get("participants_count") or 0),
            is_fork=bool(data.get("is_fork")),
            parent_repo=str(data.get("parent_repo") or ""),
            linked_urls=tuple(str(u) for u in (data.get("linked_urls") or ()) if isinstance(u, str)),
        )

    def resolve_user(self, login: str) -> GitHubUserNode | None:
        key = (login or "").strip().lower()
        if not key or is_bot_github_user(key):
            return GitHubUserNode(login=login or key, user_type="Bot") if key else None
        if key in self._mem_users:
            return self._mem_users[key]

        cached = self._cache_get(f"user:{key}")
        if isinstance(cached, dict):
            node = self._user_from_dict(cached)
            if not node.author_association:
                local_assoc = self._lookup_local_staff_association(node.login or login)
                if local_assoc:
                    node = GitHubUserNode(
                        login=node.login,
                        github_id=node.github_id,
                        user_type=node.user_type,
                        name=node.name,
                        bio=node.bio,
                        blog=node.blog,
                        twitter_username=node.twitter_username,
                        company=node.company,
                        email=node.email,
                        social_accounts=node.social_accounts,
                        repos=node.repos,
                        author_association=local_assoc,
                        linked_urls=node.linked_urls,
                    )
            self._mem_users[key] = node
            return node

        # Reuse existing github_users_cache table if populated by matcher.py.
        if self.store is not None and hasattr(self.store, "get_github_user_cache"):
            try:
                row = self.store.get_github_user_cache(key)
            except Exception:
                row = None
            if isinstance(row, dict) and row.get("fetched_at"):
                try:
                    if (self._now() - parse_time(row["fetched_at"])) <= self.cache_ttl:
                        u_login = str(row.get("github_login") or login)
                        node = GitHubUserNode(
                            login=u_login,
                            name=str(row.get("name") or ""),
                            blog=str(row.get("blog") or ""),
                            twitter_username=str(row.get("twitter_username") or ""),
                            bio=str(row.get("bio") or ""),
                            author_association=self._lookup_local_staff_association(u_login),
                        )
                        self._mem_users[key] = node
                        return node
                except Exception:
                    pass

        if not self.allow_network:
            node = GitHubUserNode(
                login=login,
                author_association=self._lookup_local_staff_association(login),
            )
            self._mem_users[key] = node
            return node

        try:
            raw = self._user_fetcher(login, self.github_token)
        except (TransientAPIError, RuntimeError, ValueError) as err:
            log.debug("GitHub user lookup failed for %s: %s", login, err)
            node = GitHubUserNode(login=login)
            self._mem_users[key] = node
            return node

        repos_compact: list[dict[str, Any]] = []
        if isinstance(raw, dict) and str(raw.get("type") or "User") == "User":
            try:
                raw_repos = self._user_repos_fetcher(login, self.github_token, per_page=30)
                for r in raw_repos[:30]:
                    if isinstance(r, dict):
                        parent = r.get("parent") if isinstance(r.get("parent"), dict) else {}
                        repos_compact.append({
                            "name": str(r.get("name") or ""),
                            "full_name": str(r.get("full_name") or ""),
                            "fork": bool(r.get("fork")),
                            "parent_full_name": str(parent.get("full_name") or ""),
                        })
            except (TransientAPIError, RuntimeError, ValueError):
                repos_compact = []

        compact = {
            "login": str((raw or {}).get("login") or login),
            "github_id": raw.get("id") if isinstance(raw, dict) and isinstance(raw.get("id"), int) else None,
            "user_type": str((raw or {}).get("type") or "User"),
            "name": str((raw or {}).get("name") or ""),
            "bio": str((raw or {}).get("bio") or ""),
            "blog": str((raw or {}).get("blog") or ""),
            "twitter_username": str((raw or {}).get("twitter_username") or ""),
            "company": str((raw or {}).get("company") or ""),
            "email": str((raw or {}).get("email") or ""),
            "repos": repos_compact,
        }
        self._cache_put(f"user:{key}", compact)
        node = self._user_from_dict(compact)
        self._mem_users[key] = node
        return node

    @staticmethod
    def _user_from_dict(data: dict[str, Any]) -> GitHubUserNode:
        raw_socials = data.get("social_accounts")
        socials = tuple(
            dict(item) for item in (raw_socials or ()) if isinstance(item, dict)
        )
        raw_repos = data.get("repos")
        repos = tuple(
            dict(item) for item in (raw_repos or ()) if isinstance(item, dict)
        )
        return GitHubUserNode(
            login=str(data.get("login") or ""),
            github_id=data.get("github_id") if isinstance(data.get("github_id"), int) else None,
            user_type=str(data.get("user_type") or "User"),
            name=str(data.get("name") or ""),
            bio=str(data.get("bio") or ""),
            blog=str(data.get("blog") or ""),
            twitter_username=str(data.get("twitter_username") or ""),
            company=str(data.get("company") or ""),
            email=str(data.get("email") or ""),
            social_accounts=socials,
            repos=repos,
            author_association=str(data.get("author_association") or ""),
            linked_urls=tuple(str(u) for u in (data.get("linked_urls") or ()) if isinstance(u, str)),
        )


def _base_path_score(
    ref: ExtractedGitHubRef,
    entity: GitHubEntityInfo,
    *,
    first_person: bool,
    third_party_asking: bool,
    is_reply: bool,
    tracked_repository: str,
    synthetic_pr_link: bool = False,
) -> tuple[float, str, list[str]]:
    """Compute base score, signal label, and context modifiers for one message->entity->user path."""
    modifiers: list[str] = []
    tracked_low = (tracked_repository or "BerriAI/litellm").strip().lower()
    tracked_name = tracked_low.split("/", 1)[-1]

    if synthetic_pr_link:
        first_person = False
        modifiers.append("synthetic_pr_link")

    if ref.kind == "self_claim":
        score = 0.82
        signal = "self_handle_claim"
    elif ref.kind == "profile":
        if first_person:
            score = 0.80
            signal = "profile_url_first_person"
        elif third_party_asking or is_reply:
            score = 0.22
            signal = "profile_url_third_party"
        else:
            score = 0.62
            signal = "profile_url_bare"
    elif ref.kind == "pr":
        if first_person and not synthetic_pr_link:
            score = 0.72
            signal = "pr_authored_first_person"
        elif third_party_asking:
            score = 0.08
            signal = "pr_third_party_asking"
        else:
            score = 0.32
            signal = "pr_paste_neutral"
    elif ref.kind == "issue":
        if first_person:
            score = 0.64
            signal = "issue_opened_first_person"
        elif third_party_asking:
            score = 0.05
            signal = "issue_third_party_asking"
        else:
            score = 0.20
            signal = "issue_paste_neutral"
        if entity.comments_count >= 10 or entity.participants_count >= 5:
            score -= 0.18
            modifiers.append("high_traffic_issue")
    elif ref.kind == "commit":
        if first_person:
            score = 0.68
            signal = "commit_authored_first_person"
        elif third_party_asking:
            score = 0.06
            signal = "commit_third_party_asking"
        else:
            score = 0.28
            signal = "commit_paste_neutral"
    elif ref.kind == "repo":
        is_tracked_fork = (
            (entity.parent_repo or "").strip().lower() == tracked_low
            or (entity.is_fork and (ref.repo or "").strip().lower() == tracked_name)
            or (ref.repo or "").strip().lower() == tracked_name
        )
        if is_tracked_fork:
            score = 0.80 if first_person else (0.14 if third_party_asking else 0.66)
            signal = "litellm_fork_url"
        elif first_person:
            score = 0.60
            signal = "repo_url_first_person"
        elif third_party_asking:
            score = 0.06
            signal = "repo_url_third_party"
        else:
            score = 0.30
            signal = "repo_url_bare"
    elif ref.kind == "gist":
        if first_person:
            score = 0.65
            signal = "gist_url_first_person"
        elif third_party_asking:
            score = 0.08
            signal = "gist_url_third_party"
        else:
            score = 0.42
            signal = "gist_url_bare"
    else:
        score = 0.10
        signal = f"github_{ref.kind}"

    if is_reply and ref.kind not in {"self_claim", "profile"}:
        if first_person:
            score -= 0.03
            modifiers.append("reply_with_ownership")
        else:
            score -= 0.18
            modifiers.append("reply_to_other_user")

    if synthetic_pr_link and ref.kind == "pr":
        score = min(score, 0.32)

    return max(0.0, score), signal, modifiers


def infer_contributor_identity(
    discord_user: DiscordUserNode,
    messages: list[MessageNode],
    *,
    resolver: Any,
    tracked_repository: str = "BerriAI/litellm",
    maintainer_logins: set[str] | frozenset[str] | tuple[str, ...] = (),
    org_members: set[str] | frozenset[str] | tuple[str, ...] = (),
    store: Any = None,
    accept_threshold: float = DEFAULT_ACCEPT_THRESHOLD,
    min_candidate_score: float = DEFAULT_MIN_CANDIDATE_SCORE,
    max_depth: int = DEFAULT_MAX_DEPTH,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
) -> InferenceResult:
    """Run depth-limited DFS over the Discord-user evidence graph and score candidates."""
    effective_store = store if store is not None else getattr(resolver, "store", None)
    depth_limit = max(2, min(int(max_depth), 6))
    root_node = ("discord_user", discord_user.discord_user_id)

    paths_explored = 0
    cycles_pruned = 0
    expansions = 0

    candidate_paths: dict[str, list[PathEvidence]] = {}
    candidate_users: dict[str, GitHubUserNode] = {}
    candidate_ids: dict[str, int] = {}
    candidate_is_maintainer: dict[str, bool] = {}
    candidate_is_bot: dict[str, bool] = {}
    candidate_auto_accept: dict[str, bool] = {}
    urls_found: list[dict[str, str]] = []
    seen_url_keys: set[str] = set()

    def _record_path(ev: PathEvidence) -> None:
        key = ev.github_login.lower()
        candidate_paths.setdefault(key, []).append(ev)
        if ev.github_id and key not in candidate_ids:
            candidate_ids[key] = ev.github_id

    def _dfs_from_ref(
        ref: ExtractedGitHubRef,
        *,
        msg: MessageNode,
        first_person: bool,
        third_party_asking: bool,
        synthetic_pr_link: bool,
        snippet: str,
        depth: int,
        visited: frozenset[tuple[str, str]],
        trail: tuple[str, ...],
    ) -> None:
        nonlocal paths_explored, cycles_pruned, expansions
        if expansions >= MAX_DFS_EXPANSIONS:
            return
        if depth > depth_limit:
            return
        url_node = ("github_url", ref.canonical_key)
        if url_node in visited:
            cycles_pruned += 1
            return
        expansions += 1
        next_visited = visited | {url_node}
        next_trail = trail + (f"url:{ref.canonical_key}",)

        entity = resolver.resolve_entity(ref) if resolver is not None else None
        if entity is None:
            return

        # Candidate GitHub logins linked to this entity (author/opener, plus committer if distinct for commits).
        linked_logins: list[tuple[str, int | None, str, str]] = []
        if entity.author_login:
            linked_logins.append((
                entity.author_login,
                entity.author_id,
                entity.author_type,
                entity.author_association,
            ))
        if (
            ref.kind == "commit"
            and entity.committer_login
            and entity.committer_login.lower() != entity.author_login.lower()
            and not is_bot_github_user(entity.committer_login)
        ):
            linked_logins.append((entity.committer_login, entity.committer_id, "User", ""))

        base_score, signal, modifiers = _base_path_score(
            ref,
            entity,
            first_person=first_person,
            third_party_asking=third_party_asking,
            is_reply=msg.is_reply,
            tracked_repository=tracked_repository,
            synthetic_pr_link=synthetic_pr_link,
        )

        # Traverse entity -> github_user (depth + 1)
        if depth + 1 <= depth_limit:
            for raw_login, raw_id, raw_type, raw_assoc in linked_logins:
                login_low = raw_login.strip().lower()
                if not login_low:
                    continue
                user_node_id = ("github_user", login_low)
                if user_node_id in next_visited:
                    cycles_pruned += 1
                    continue
                user_visited = next_visited | {user_node_id}
                user_trail = next_trail + (f"gh:{login_low}",)

                gh_user = resolver.resolve_user(raw_login) if resolver is not None else GitHubUserNode(login=raw_login)
                if gh_user is None:
                    gh_user = GitHubUserNode(login=raw_login, github_id=raw_id, user_type=raw_type)
                canonical_login = gh_user.login or raw_login
                resolved_id = gh_user.github_id or raw_id
                candidate_users[login_low] = gh_user
                if resolved_id:
                    candidate_ids[login_low] = resolved_id

                bot_flag = is_bot_github_user(canonical_login, gh_user.user_type or raw_type)
                if bot_flag:
                    candidate_is_bot[login_low] = True
                maint_flag = is_staff_login(
                    canonical_login,
                    raw_assoc or gh_user.author_association,
                    maintainer_logins=maintainer_logins,
                    org_members=org_members,
                    store=effective_store,
                ) or (
                    canonical_login.lower() != raw_login.strip().lower()
                    and is_staff_login(
                        raw_login,
                        raw_assoc or gh_user.author_association,
                        maintainer_logins=maintainer_logins,
                        org_members=org_members,
                        store=effective_store,
                    )
                )
                if maint_flag:
                    candidate_is_maintainer[login_low] = True

                path_score = base_score
                path_mods = list(modifiers)
                if bot_flag:
                    path_score = 0.0
                    path_mods.append("bot_account")
                elif maint_flag:
                    path_score = max(0.0, path_score - 0.45)
                    path_mods.append("maintainer_or_staff")

                paths_explored += 1
                _record_path(PathEvidence(
                    github_login=canonical_login,
                    github_id=resolved_id,
                    path=user_trail,
                    signal=signal,
                    score=path_score,
                    depth=depth + 1,
                    message_id=msg.message_id,
                    entity_key=entity.entity_key,
                    url=ref.url,
                    message_url=msg.message_url,
                    snippet=snippet,
                    modifiers=tuple(path_mods),
                ))

                # Depth + 2: traverse any secondary GitHub URLs linked from the entity or user profile
                # while enforcing the visited set (explicitly exercises cycle handling!).
                if depth + 2 <= depth_limit and not bot_flag:
                    secondary_urls = (*entity.linked_urls, *gh_user.linked_urls)
                    for sec_url in secondary_urls[:6]:
                        for sec_ref in extract_github_refs(sec_url, tracked_repository=tracked_repository):
                            sec_node = ("github_url", sec_ref.canonical_key)
                            if sec_node in user_visited:
                                cycles_pruned += 1
                                continue
                            _dfs_from_ref(
                                sec_ref,
                                msg=msg,
                                first_person=False,
                                third_party_asking=third_party_asking,
                                synthetic_pr_link=False,
                                snippet=snippet,
                                depth=depth + 2,
                                visited=user_visited,
                                trail=user_trail,
                            )

    # Depth 0 -> Depth 1: expand each message authored by discord_user.
    root_visited = frozenset({root_node})
    for msg in messages:
        if expansions >= MAX_DFS_EXPANSIONS:
            break
        msg_node = ("message", msg.message_id)
        if msg_node in root_visited:
            cycles_pruned += 1
            continue
        refs = extract_github_refs(
            msg.content,
            embeds=msg.embeds,
            tracked_repository=tracked_repository,
        )
        if not refs:
            continue
        for r in refs:
            if r.canonical_key not in seen_url_keys:
                seen_url_keys.add(r.canonical_key)
                urls_found.append({"kind": r.kind, "key": r.canonical_key, "url": r.url})
        total_github_links = sum(1 for r in refs if r.kind != "self_claim")
        snippet = " ".join((msg.content or "").split())[:160]
        msg_visited = root_visited | {msg_node}
        msg_trail = (f"discord:{discord_user.discord_user_id}", f"msg:{msg.message_id}")

        for ref in refs:
            first_person, third_party_asking = _classify_ref_tone(
                msg.content,
                ref,
                total_github_links=total_github_links,
                synthetic_pr_link=msg.synthetic_pr_link,
            )
            _dfs_from_ref(
                ref,
                msg=msg,
                first_person=first_person,
                third_party_asking=third_party_asking,
                synthetic_pr_link=msg.synthetic_pr_link,
                snippet=snippet,
                depth=2,
                visited=msg_visited,
                trail=msg_trail,
            )

    # Aggregate path scores + depth-4 back-edges per candidate GitHub login.
    distinct_non_bot_authors = {
        login_low
        for login_low in candidate_paths
        if not candidate_is_bot.get(login_low, False)
    }

    scored_candidates: list[CandidateScore] = []
    for login_low, paths in candidate_paths.items():
        gh_user = candidate_users.get(login_low, GitHubUserNode(login=login_low))
        canonical_login = gh_user.login or login_low
        gh_id = candidate_ids.get(login_low)
        is_bot = candidate_is_bot.get(login_low, False)
        is_maint = candidate_is_maintainer.get(login_low, False) or is_staff_login(
            canonical_login,
            gh_user.author_association,
            maintainer_logins=maintainer_logins,
            org_members=org_members,
            store=effective_store,
        )

        if is_bot:
            continue

        # Sort paths strongest first.
        ordered_paths = sorted(paths, key=lambda p: p.score, reverse=True)
        best_path = ordered_paths[0].score

        # Repeated pastes of distinct entities by the same author.
        positive_entities: set[str] = set()
        for p in ordered_paths:
            if p.score >= 0.15 and p.entity_key:
                positive_entities.add(p.entity_key)
        extra_entities = max(0, len(positive_entities) - 1)
        repeat_bonus = 0.0
        for idx in range(extra_entities):
            if idx == 0:
                repeat_bonus += 0.12
            elif idx == 1:
                repeat_bonus += 0.08
            else:
                repeat_bonus += 0.05
        repeat_bonus = min(0.30, repeat_bonus)

        # Depth-4 back-edges from GitHub user's profile/repos closing back to discord_user.
        back_edges_scored = _evaluate_back_edges(
            discord_user,
            gh_user,
            tracked_repository=tracked_repository,
        )
        back_edge_bonus = min(0.55, sum(weight for _, weight in back_edges_scored))
        back_edge_names = tuple(name for name, _ in back_edges_scored)

        has_explicit_self = any(
            p.signal in {"self_handle_claim", "profile_url_first_person"} for p in ordered_paths
        )
        has_staff_verified_back_edge = any(
            edge in _STAFF_VERIFIED_BACK_EDGES for edge in back_edge_names
        )
        has_identity_back_edge = any(
            edge in _IDENTITY_BACK_EDGES for edge in back_edge_names
        )
        staff_override_allowed = has_explicit_self and has_staff_verified_back_edge

        # Multi-author poster penalty: pasting PRs from >= 3 distinct authors suggests triage/discussion, not self-authorship.
        multi_author_penalty = 0.0
        if len(distinct_non_bot_authors) >= 3 and not has_explicit_self and not has_staff_verified_back_edge:
            multi_author_penalty = 0.25

        # Do not let generic back-edges (like litellm_fork) rescue a pure third-party asking link.
        if best_path <= 0.10 and not has_explicit_self and "back_edge:discord_id_in_profile" not in back_edge_names:
            effective_back_edge = min(back_edge_bonus, 0.12)
        elif is_maint and not staff_override_allowed:
            effective_back_edge = min(back_edge_bonus, 0.15)
        else:
            effective_back_edge = back_edge_bonus

        total_score = max(0.0, min(0.98, best_path + repeat_bonus + effective_back_edge - multi_author_penalty))
        allow_auto_accept = True

        # Rule 2: Never auto-accept a staff candidate unless explicit self-claim + verified back-edge exist.
        if is_maint and not staff_override_allowed:
            total_score = min(total_score, 0.30)
            allow_auto_accept = False

        # Rule 4: Weak-evidence gate when there is no name/handle/profile back-edge.
        weak_evidence_capped = False
        if not has_identity_back_edge:
            all_link_paths = bool(ordered_paths) and all(
                p.signal in _WEAK_LINK_PATH_SIGNALS for p in ordered_paths
            )
            pr_count = 0
            if effective_store is not None and hasattr(effective_store, "contributor_pr_count_for_login"):
                try:
                    pr_count = int(
                        effective_store.contributor_pr_count_for_login(
                            canonical_login,
                            tracked_repository,
                            github_id=gh_id,
                        )
                        or 0
                    )
                except Exception:
                    pr_count = 0
            if (all_link_paths and len(positive_entities) <= 2) or pr_count >= 50:
                total_score = min(total_score, 0.60)
                allow_auto_accept = False
                weak_evidence_capped = True

        ev_dicts: list[dict[str, Any]] = [p.to_dict() for p in ordered_paths[:10] if abs(p.score) >= 1e-6]
        for edge_name, weight in back_edges_scored:
            if weight <= 0.0:
                continue
            ev_dicts.append({
                "github_login": canonical_login,
                "github_id": gh_id,
                "path": [f"gh:{login_low}", edge_name, f"discord:{discord_user.discord_user_id}"],
                "signal": edge_name,
                "description": describe_evidence_signal(edge_name),
                "score": round(weight, 4),
                "depth": min(depth_limit, 4),
                "modifiers": [],
            })
        if repeat_bonus > 0:
            ev_dicts.append({
                "github_login": canonical_login,
                "github_id": gh_id,
                "path": [f"discord:{discord_user.discord_user_id}", f"repeated_entities:{len(positive_entities)}", f"gh:{login_low}"],
                "signal": "repeated_author_pastes",
                "description": describe_evidence_signal("repeated_author_pastes"),
                "score": round(repeat_bonus, 4),
                "depth": 2,
                "modifiers": [],
            })
        if multi_author_penalty > 0:
            ev_dicts.append({
                "github_login": canonical_login,
                "github_id": gh_id,
                "path": [f"discord:{discord_user.discord_user_id}", f"distinct_authors:{len(distinct_non_bot_authors)}"],
                "signal": "multi_author_poster_penalty",
                "description": describe_evidence_signal("multi_author_poster_penalty"),
                "score": round(-multi_author_penalty, 4),
                "depth": 1,
                "modifiers": ["negative_signal"],
            })

        ev_dicts = filter_evidence_items(ev_dicts)
        if is_maint and ev_dicts and not any(
            "maintainer_or_staff" in (ev.get("modifiers") or ()) for ev in ev_dicts
        ):
            mods = list(ev_dicts[0].get("modifiers") or ())
            mods.append("maintainer_or_staff")
            ev_dicts[0] = {**ev_dicts[0], "modifiers": mods}
        if weak_evidence_capped and ev_dicts and not any(
            "weak_evidence_gate" in (ev.get("modifiers") or ()) for ev in ev_dicts
        ):
            mods = list(ev_dicts[0].get("modifiers") or ())
            mods.append("weak_evidence_gate")
            ev_dicts[0] = {**ev_dicts[0], "modifiers": mods}

        pos_weight = positive_evidence_weight(ev_dicts)
        if pos_weight > 0.0 and total_score >= min_candidate_score:
            candidate_auto_accept[login_low] = allow_auto_accept
            scored_candidates.append(CandidateScore(
                github_login=canonical_login,
                github_id=gh_id,
                score=round(total_score, 4),
                evidence=tuple(ev_dicts),
                back_edges=back_edge_names,
                distinct_entities=len(positive_entities),
                is_bot=False,
                is_maintainer=is_maint,
            ))

    scored_candidates.sort(key=lambda c: (c.score, c.distinct_entities), reverse=True)

    accepted_login: str | None = None
    accepted_github_id: int | None = None
    accepted_score = 0.0
    accepted_evidence: tuple[dict[str, Any], ...] = ()
    ambiguous = False

    if scored_candidates:
        top = scored_candidates[0]
        if top.score >= accept_threshold and candidate_auto_accept.get(top.github_login.lower(), False):
            if len(scored_candidates) >= 2 and scored_candidates[1].score >= accept_threshold and (
                top.score - scored_candidates[1].score
            ) < ambiguity_margin:
                ambiguous = True
            else:
                accepted_login = top.github_login
                accepted_github_id = top.github_id
                accepted_score = top.score
                accepted_evidence = top.evidence

    return InferenceResult(
        discord_user_id=discord_user.discord_user_id,
        accepted_login=accepted_login,
        accepted_github_id=accepted_github_id,
        accepted_score=accepted_score,
        accepted_evidence=accepted_evidence,
        candidates=tuple(c for c in scored_candidates if c.score >= min_candidate_score),
        paths_explored=paths_explored,
        cycles_pruned=cycles_pruned,
        ambiguous=ambiguous,
        urls_found=tuple(urls_found),
    )
