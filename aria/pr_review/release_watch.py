"""On-demand PR release watching and stable-release matching for Aria.

Supports users asking Aria in a Discord thread (review thread or general thread
where Aria is @mentioned) to reply in-thread when a PR ships in a stable LiteLLM
release. Also provides the shared stable-release filter, single-compare per-tag
PR extraction (cached in SQLite), and commit-ancestry fallback used by the
10-minute lifecycle poller.

All GitHub operations are strictly read-only. All Discord output is sanitized
with ``discord_safe`` and ``redact_secrets`` and posted with empty
``allowed_mentions``.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from aria.core import api as _api
from aria.core.config import Config, is_discord_id
from aria.core.schedule import UTC, iso, parse_time
from aria.core.store import Store
from aria.pr_review.reviews import (
    asks_for_review,
    discord_safe,
    mentions_bot_in_text,
    redact_secrets,
    replies_to_bot,
    thread_message_skip_reason,
    wants_recheck,
)

MAX_WATCH_PRS = 5
_MAX_PR_NUMBER = 10_000_000
_MAX_UNCACHED_TAG_COMPARES = 5
_MAX_ANCESTRY_CHECKS_PER_PR = 3
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")

# Matches prerelease / non-stable tag suffixes such as -rc, -rc.1, -dev, -dev.1,
# .dev1, -alpha, -beta, -nightly, -pre, -preview, -canary, -snapshot, -test.
_PRERELEASE_TAG_RE = re.compile(
    r"(?i)(?:[-._](?:rc|dev|alpha|beta|nightly|pre|preview|canary|snapshot|test)(?:[-._0-9]|$)"
    r"|\d(?:rc|dev|alpha|beta)\d*)"
)

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_DISCORD_TOKEN_RE = re.compile(r"<(?:@!?|@&|#|a?:[A-Za-z0-9_]+:)[0-9]{1,22}>")
_URL_RE = re.compile(r"https?://[^\s<>`\"']+", re.IGNORECASE)
_URL_TRAILING_PUNCT = ".,;!?:)]}'\"`*_~"

_PULL_SHORTHAND_RE = re.compile(
    r"(?i)(?<![<A-Za-z0-9_/.\\-])pull/([1-9][0-9]{0,7})(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
)
_BARE_PR_RE = re.compile(
    r"(?i)(?<![<A-Za-z0-9_/#])(?:#|\b(?:prs?|pull(?:\s+requests?)?)\s*#?\s*)([1-9][0-9]{0,7})\b"
)
_PRECEDENT_PR_RE = re.compile(
    r"(?i)\b(?:like|the\s+way|similar\s+to|modeled\s+(?:after|on)|as\s+(?:in|with)|same\s+as|"
    r"following|compared\s+to|precedent(?:\s+(?:of|like|in))?|example(?:\s+(?:of|like|in))?|"
    r"just\s+like|inspired\s+by|fixes|closes|resolves)\s+(?:pr\s+)?#([1-9][0-9]*)\b"
)

_COMMIT_SQUASH_PR_RE = re.compile(r"\(#([1-9][0-9]*)\)")
_COMMIT_MERGE_PR_RE = re.compile(r"(?i)\bMerge\s+pull\s+request\s+#([1-9][0-9]*)\b")
_RELEASE_HASH_PR_RE = re.compile(r"(?<![0-9A-Za-z_])#([1-9][0-9]*)\b")
_RELEASE_PULL_SHORTHAND_RE = re.compile(r"(?i)\bpull/([1-9][0-9]*)\b")

_WATCH_NOTIFY_CLAUSE_RE = re.compile(
    r"(?i)\b(?:"
    r"reply(?:\s+(?:here|back|in\s+this\s+thread|to\s+this(?:\s+thread)?|in\s+thread))?"
    r"|ping(?:\s+(?:me|us|here|this\s+thread|back))?"
    r"|notify(?:\s+(?:me|us|here|this\s+thread))?"
    r"|alert(?:\s+(?:me|us|here))?"
    r"|tell(?:\s+(?:me|us))"
    r"|update(?:\s+(?:me|us|here|this\s+thread))?"
    r"|let\s+(?:me|us)\s+know"
    r"|lmk"
    r"|drop\s+(?:a\s+)?(?:note|message|comment|reply|ping)(?:\s+here)?"
    r"|post(?:\s+(?:here|in\s+this\s+thread|an?\s+update))?"
    r"|follow\s+up(?:\s+here)?"
    r"|give\s+(?:me|us)\s+a\s+(?:ping|shout|heads[- ]?up)"
    r")\b"
)
_WATCH_TRIGGER_RE = re.compile(r"(?i)\b(?:when|once|as\s+soon\s+as|after)\b")
_WATCH_RELEASE_TARGET_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:released|releases?|ships?|shipped|shipping)\b"
    r"|\b(?:in|into|on)\s+(?:a\s+|the\s+(?:next\s+|new\s+|upcoming\s+)?)?(?:stable\s+|new\s+|next\s+)?(?:litellm\s+)?(?:release|version)\b"
    r"|\b(?:is|it['’]?s|its|gets?|goes?)\s+out\b"
    r"|\bout\s+in\s+(?:a\s+|the\s+(?:next\s+|new\s+)?)?(?:stable\s+|new\s+|next\s+)?(?:litellm\s+)?(?:release|version)\b"
    r"|\blands?\s+in\s+(?:a\s+|the\s+(?:next\s+)?)?(?:stable\s+)?(?:litellm\s+)?release\b"
    r"|\bpublished\s+in\s+(?:a\s+|the\s+)?(?:stable\s+)?(?:litellm\s+)?release\b"
    r")"
)
_WATCH_EXPLICIT_VERB_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:watch|track)(?:ing)?\b.{0,80}\b(?:releases?|released|ships?|shipped|out\s+in\s+(?:a\s+)?release)\b"
    r"|\b(?:watch|track)(?:ing)?\s+(?:for\s+)?(?:a\s+|the\s+)?(?:stable\s+|litellm\s+)?releases?\b"
    r")"
)
_INTERROGATIVE_WHEN_RE = re.compile(
    r"(?i)(?:\bwhen\s+(?:will|was|were|did|does)\b|\bwhen\b[^.!?\n]{0,60}\b(?:was|were)\s+(?:released|shipped|out|published)\b)"
)
_MAINTAINER_CUT_RELEASE_RE = re.compile(
    r"(?i)\b(?:cut\s+a\s+release|please\s+release|can\s+(?:you|a\s+maintainer|someone)\s+(?:please\s+)?release)\b"
)
_WATCH_CLAUSE_SPLIT_RE = re.compile(r"(?i)\b(?:when|once|as\s+soon\s+as|watch|track)\b(.*)")

_ancestry_cache_lock = threading.Lock()
_ANCESTRY_CACHE_ATTR = "_release_watch_ancestry_cache"
_ANCESTRY_CACHE_MAX = 512


def _strip_code(text: str) -> str:
    return _INLINE_CODE_RE.sub(" ", _CODE_FENCE_RE.sub(" ", text or ""))


def _repo_patterns(repository: str) -> list[re.Pattern[str]]:
    owner, _, name = repository.partition("/")
    if not owner or not name:
        return []
    o, n = re.escape(owner), re.escape(name)
    return [
        re.compile(
            rf"(?i)(?<![A-Za-z0-9_/.\\@-])(?:www\.)?github\.com/{o}/{n}/pull/([1-9][0-9]{{0,7}})"
            r"(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
        ),
        re.compile(
            rf"(?i)(?<![A-Za-z0-9_/.\\-])(?:{o}/)?{n}/pull/([1-9][0-9]{{0,7}})"
            r"(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
        ),
        re.compile(rf"(?i)(?<![A-Za-z0-9_/.\\-])(?:{o}/)?{n}#([1-9][0-9]{{0,7}})\b"),
    ]


def is_stable_release_tag(tag: str) -> bool:
    """Return True when ``tag`` is a non-empty stable release tag (not dev/rc/alpha/beta/etc.)."""
    clean = str(tag or "").strip()
    if not clean:
        return False
    return _PRERELEASE_TAG_RE.search(clean) is None


def is_stable_release(rel: dict) -> bool:
    """Return True only for published, non-draft, non-prerelease stable GitHub releases."""
    if not isinstance(rel, dict):
        return False
    if rel.get("draft") or rel.get("prerelease"):
        return False
    tag = str(rel.get("tag_name") or rel.get("name") or "").strip()
    return is_stable_release_tag(tag)


def release_timestamp(rel: dict) -> datetime | None:
    """Parse a release's ``published_at`` (falling back to ``created_at``) as UTC datetime."""
    if not isinstance(rel, dict):
        return None
    raw = str(rel.get("published_at") or rel.get("created_at") or "").strip()
    if not raw:
        return None
    try:
        return parse_time(raw)
    except ValueError:
        return None


def release_tag_and_url(rel: dict, repository: str) -> tuple[str, str]:
    """Return normalized ``(tag, html_url)`` for a GitHub release object."""
    tag = str(rel.get("tag_name") or rel.get("name") or "").strip()
    url = str(rel.get("html_url") or "").strip()
    if not url and tag:
        url = f"https://github.com/{repository}/releases/tag/{tag}"
    return tag, url


def filter_stable_releases(releases: Sequence[dict]) -> list[dict]:
    """Filter ``releases`` to stable releases only, ordered newest-first."""
    indexed: list[tuple[int, float, dict]] = []
    for idx, rel in enumerate(releases or ()):
        if not is_stable_release(rel):
            continue
        ts = release_timestamp(rel)
        # Preserve original order when timestamps are missing or equal.
        ts_val = ts.timestamp() if ts is not None else float("-inf")
        indexed.append((idx, ts_val, rel))
    # Sort newest-first; tie-break by original order (earliest index first).
    indexed.sort(key=lambda item: (-item[1], item[0]))
    return [item[2] for item in indexed]


def extract_pr_numbers_from_release_text(text: str, repository: str) -> set[int]:
    """Extract all referenced PR numbers from a release body or title."""
    if not text:
        return set()
    found: set[int] = set()
    repo_esc = re.escape(repository)
    for match in re.finditer(rf"https://github\.com/{repo_esc}/pull/([1-9][0-9]*)\b", text, re.IGNORECASE):
        num = int(match.group(1))
        if 1 <= num <= _MAX_PR_NUMBER:
            found.add(num)
    for match in _RELEASE_HASH_PR_RE.finditer(text):
        num = int(match.group(1))
        if 1 <= num <= _MAX_PR_NUMBER:
            found.add(num)
    for match in _RELEASE_PULL_SHORTHAND_RE.finditer(text):
        num = int(match.group(1))
        if 1 <= num <= _MAX_PR_NUMBER:
            found.add(num)
    return found


def extract_pr_numbers_from_compare(compare_payload: dict | None) -> set[int]:
    """Collect PR numbers from commit messages in a GitHub compare response."""
    if not isinstance(compare_payload, dict):
        return set()
    commits = compare_payload.get("commits")
    if not isinstance(commits, list):
        return set()
    found: set[int] = set()
    for item in commits:
        if not isinstance(item, dict):
            continue
        commit_obj = item.get("commit")
        msg = str(commit_obj.get("message") or "") if isinstance(commit_obj, dict) else str(item.get("message") or "")
        if not msg:
            continue
        for pat in (_COMMIT_SQUASH_PR_RE, _COMMIT_MERGE_PR_RE):
            for match in pat.finditer(msg):
                num = int(match.group(1))
                if 1 <= num <= _MAX_PR_NUMBER:
                    found.add(num)
    return found


def collect_stable_release_prs(
    store: Store | None,
    repository: str,
    stable_releases: Sequence[dict],
    *,
    release_index: int,
    compare_fetcher: Callable[[str, str, str], dict[str, Any]] | None = None,
    now_iso: str = "",
    allow_compare: bool = True,
) -> tuple[set[int], bool]:
    """Return ``(pr_numbers, ran_compare)`` for ``stable_releases[release_index]``.

    Checks the SQLite per-tag cache first. When uncached and a previous stable tag
    exists, runs ONE ``compare(prev_stable_tag...new_stable_tag)`` call, merges commit
    PR numbers with PR numbers mentioned in the release body/name, and persists the
    combined set in SQLite so subsequent checks cost zero GitHub calls.
    """
    rel = stable_releases[release_index]
    tag, _url = release_tag_and_url(rel, repository)
    if not tag:
        return set(), False

    body_prs = (
        extract_pr_numbers_from_release_text(str(rel.get("body") or ""), repository)
        | extract_pr_numbers_from_release_text(str(rel.get("name") or ""), repository)
    )

    if store is not None:
        cached = store.get_release_tag_prs(repository, tag)
        if cached is not None:
            return cached | body_prs, False

    prev_tag = ""
    if release_index + 1 < len(stable_releases):
        prev_tag, _ = release_tag_and_url(stable_releases[release_index + 1], repository)

    if not prev_tag or not allow_compare or compare_fetcher is None:
        return body_prs, False

    try:
        payload = compare_fetcher(repository, prev_tag, tag)
    except Exception as error:
        logging.debug("Release compare %s...%s failed for %s: %s", prev_tag, tag, repository, error)
        return body_prs, True

    combined = body_prs | extract_pr_numbers_from_compare(payload)
    if store is not None:
        try:
            store.save_release_tag_prs(
                repository,
                tag,
                combined,
                prev_tag_name=prev_tag,
                computed_at=now_iso or iso(datetime.now(UTC)),
            )
        except Exception:
            logging.debug("Could not cache release PR set for %s %s", repository, tag, exc_info=True)
    return combined, True


def _get_store_ancestry_cache(store: Store | None) -> dict[tuple[str, str, str], bool]:
    if store is None:
        return {}
    with _ancestry_cache_lock:
        cache = getattr(store, _ANCESTRY_CACHE_ATTR, None)
        if not isinstance(cache, dict):
            cache = {}
            setattr(store, _ANCESTRY_CACHE_ATTR, cache)
        return cache


def commit_included_in_release_tag(
    store: Store | None,
    repository: str,
    tag: str,
    merge_commit_sha: str,
    *,
    compare_fetcher: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> bool:
    """Check whether ``merge_commit_sha`` is an ancestor of ``tag`` via ``compare(tag...sha)``.

    GitHub compare returns ``status == "behind"`` or ``"identical"`` when ``head``
    (``merge_commit_sha``) is already contained in ``base`` (``tag``).
    """
    clean_tag = str(tag or "").strip()
    clean_sha = str(merge_commit_sha or "").strip().lower()
    if not clean_tag or not _SHA40_RE.fullmatch(clean_sha) or compare_fetcher is None:
        return False

    key = (repository.lower(), clean_tag, clean_sha)
    cache = _get_store_ancestry_cache(store)
    with _ancestry_cache_lock:
        if key in cache:
            return cache[key]

    try:
        payload = compare_fetcher(repository, clean_tag, clean_sha)
    except Exception as error:
        logging.debug("Release ancestry compare %s...%s failed for %s: %s", clean_tag, clean_sha[:10], repository, error)
        return False

    status = str(payload.get("status") or "").strip().lower() if isinstance(payload, dict) else ""
    included = status in {"behind", "identical"}
    if store is not None and status in {"behind", "identical", "ahead", "diverged"}:
        with _ancestry_cache_lock:
            if len(cache) >= _ANCESTRY_CACHE_MAX and key not in cache:
                cache.clear()
            cache[key] = included
    return included


def find_pr_in_stable_releases(
    stable_releases: Sequence[dict],
    repository: str,
    pr_number: int,
    merged_dt: datetime | None,
    *,
    merge_commit_sha: str = "",
    store: Store | None = None,
    compare_fetcher: Callable[[str, str, str], dict[str, Any]] | None = None,
    now_iso: str = "",
    allow_ancestry_fallback: bool = True,
    max_uncached_compares: int = _MAX_UNCACHED_TAG_COMPARES,
    max_ancestry_checks: int = _MAX_ANCESTRY_CHECKS_PER_PR,
) -> tuple[str, str] | None:
    """Return ``(tag, html_url)`` for the earliest stable release containing ``pr_number``.

    1. Uses cached single-compare PR sets (``compare(prev_stable_tag...new_stable_tag)``)
       plus PR references in release body/notes.
    2. For any PR not matched in the compare/body set (e.g. cherry-picked backports onto
       ``stable/*``), falls back to commit-ancestry checks via ``compare(tag...merge_commit_sha)``
       only when ``merge_commit_sha`` is a 40-char SHA and ``merged_dt <= release_dt``.
    """
    if not stable_releases:
        return None
    cutoff = merged_dt - timedelta(days=1) if merged_dt is not None else None

    # Candidate indices in newest-first order.
    candidates: list[tuple[int, dict, datetime | None]] = []
    for idx, rel in enumerate(stable_releases):
        rel_dt = release_timestamp(rel)
        if cutoff is not None and rel_dt is not None and rel_dt < cutoff:
            continue
        candidates.append((idx, rel, rel_dt))

    if not candidates:
        return None

    # Limit uncached tag-to-tag compares to the most recent candidates to bound API usage.
    allowed_compare_indices = {idx for idx, _rel, _dt in candidates[: max(0, int(max_uncached_compares))]}

    # Check oldest-to-newest so we report the earliest stable release that shipped the PR.
    for idx, rel, _rel_dt in reversed(candidates):
        pr_set, _ran = collect_stable_release_prs(
            store,
            repository,
            stable_releases,
            release_index=idx,
            compare_fetcher=compare_fetcher,
            now_iso=now_iso,
            allow_compare=(idx in allowed_compare_indices),
        )
        if pr_number in pr_set:
            return release_tag_and_url(rel, repository)

    # Backport / branch-cut fallback: check commit ancestry via compare(tag...merge_commit_sha).
    clean_sha = str(merge_commit_sha or "").strip()
    if (
        allow_ancestry_fallback
        and compare_fetcher is not None
        and merged_dt is not None
        and _SHA40_RE.fullmatch(clean_sha)
    ):
        ancestry_candidates = [
            (idx, rel, rel_dt)
            for idx, rel, rel_dt in candidates
            if rel_dt is not None and merged_dt <= rel_dt
        ][: max(0, int(max_ancestry_checks))]
        for _idx, rel, _rel_dt in reversed(ancestry_candidates):
            tag, url = release_tag_and_url(rel, repository)
            if commit_included_in_release_tag(
                store,
                repository,
                tag,
                clean_sha,
                compare_fetcher=compare_fetcher,
            ):
                return tag, url

    return None


def extract_pr_numbers_from_message_text(
    text: str,
    repository: str,
    *,
    exclude_precedents: bool = False,
) -> list[int]:
    """Extract ordered unique PR numbers from one Discord message string."""
    raw = str(text or "").strip()
    if not raw:
        return []
    cleaned_input = _DISCORD_TOKEN_RE.sub(" ", _strip_code(raw))
    hits: list[tuple[int, int]] = []
    mask_chars = list(cleaned_input)

    for match in _URL_RE.finditer(cleaned_input):
        cleaned_url = match.group(0).rstrip(_URL_TRAILING_PUNCT)
        end = match.start() + len(cleaned_url)
        for idx in range(match.start(), end):
            mask_chars[idx] = " "
        try:
            parsed = urlsplit(cleaned_url)
        except ValueError:
            continue
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or host not in {"github.com", "www.github.com"}:
            continue
        if parsed.username or parsed.password:
            continue
        path_match = re.fullmatch(r"/([^/]+/[^/]+)/pull/([1-9][0-9]{0,7})(?:/.*)?", parsed.path)
        if path_match and path_match.group(1).lower() == repository.lower():
            num = int(path_match.group(2))
            if 1 <= num <= _MAX_PR_NUMBER:
                hits.append((match.start(), num))

    masked = "".join(mask_chars)
    precedent_nums = (
        {int(m.group(1)) for m in _PRECEDENT_PR_RE.finditer(masked)}
        if exclude_precedents
        else set()
    )
    for pattern in _repo_patterns(repository):
        for match in pattern.finditer(masked):
            num = int(match.group(1))
            if 1 <= num <= _MAX_PR_NUMBER:
                hits.append((match.start(), num))
    for pattern in (_PULL_SHORTHAND_RE, _BARE_PR_RE):
        for match in pattern.finditer(masked):
            num = int(match.group(1))
            if 1 <= num <= _MAX_PR_NUMBER and num not in precedent_nums:
                hits.append((match.start(), num))

    hits.sort(key=lambda item: item[0])
    out: list[int] = []
    for _pos, num in hits:
        if num not in out:
            out.append(num)
            if len(out) >= MAX_WATCH_PRS:
                break
    return out


def extract_watch_pr_numbers(
    message: dict,
    repository: str,
    *,
    thread_pr_numbers: Sequence[int] = (),
) -> list[int]:
    """Resolve PR number(s) to watch: user's latest message first, thread's tracked PR second."""
    if isinstance(message, dict):
        content = str(message.get("content") or "")
        clause_match = _WATCH_CLAUSE_SPLIT_RE.search(_DISCORD_TOKEN_RE.sub(" ", _strip_code(content)))
        if clause_match:
            clause_nums = extract_pr_numbers_from_message_text(clause_match.group(1), repository)
            if clause_nums:
                return clause_nums

        parts = [content]
        for embed in message.get("embeds") or ():
            if isinstance(embed, dict):
                for key in ("url", "title", "description"):
                    if embed.get(key):
                        parts.append(str(embed[key]))
        msg_nums = extract_pr_numbers_from_message_text("\n".join(parts), repository)
        if msg_nums:
            return msg_nums

    fallback = [int(n) for n in thread_pr_numbers if isinstance(n, int) and n > 0]
    if fallback:
        return [fallback[0]]

    if isinstance(message, dict):
        referenced = message.get("referenced_message")
        if isinstance(referenced, dict):
            ref_parts = [str(referenced.get("content") or "")]
            for embed in referenced.get("embeds") or ():
                if isinstance(embed, dict):
                    for key in ("url", "title", "description"):
                        if embed.get(key):
                            ref_parts.append(str(embed[key]))
            ref_nums = extract_pr_numbers_from_message_text("\n".join(ref_parts), repository)
            if ref_nums:
                return ref_nums

    return []


def is_release_watch_text(text: str) -> bool:
    """Deterministic matcher for release-watch requests (notify/reply/ping when PR ships/releases)."""
    cleaned = _DISCORD_TOKEN_RE.sub(" ", _strip_code(text or "")).strip()
    if not cleaned:
        return False
    if _MAINTAINER_CUT_RELEASE_RE.search(cleaned):
        return False
    if _WATCH_EXPLICIT_VERB_RE.search(cleaned):
        return True
    if not _WATCH_NOTIFY_CLAUSE_RE.search(cleaned):
        return False
    if not _WATCH_TRIGGER_RE.search(cleaned):
        return False
    if _INTERROGATIVE_WHEN_RE.search(cleaned):
        return False
    return bool(_WATCH_RELEASE_TARGET_RE.search(cleaned))


def is_release_watch_request(
    config: Config,
    message: dict,
    *,
    in_review_thread: bool = False,
) -> bool:
    """True when a non-bot Discord thread message asks Aria to notify when a PR is released."""
    if not isinstance(message, dict):
        return False
    author = message.get("author") or {}
    if author.get("bot") or message.get("webhook_id"):
        return False
    if (
        message.get("channel_type") == 1
        or message.get("is_dm")
        or ("guild_id" in message and not str(message.get("guild_id") or "").strip())
    ):
        return False

    if in_review_thread:
        if thread_message_skip_reason(config, message) is not None:
            return False
    else:
        if not (mentions_bot_in_text(config, message) or replies_to_bot(config, message)):
            return False

    content = str(message.get("content") or "")
    cleaned = _DISCORD_TOKEN_RE.sub(" ", _strip_code(content)).strip()
    if not cleaned:
        return False
    if asks_for_review(cleaned) or wants_recheck(cleaned):
        return False
    return is_release_watch_text(cleaned)


def _is_not_found_error(error: Exception) -> bool:
    cause = getattr(error, "__cause__", None)
    for err in (error, cause):
        if getattr(err, "code", None) in {404, 410}:
            return True
    text = str(error)
    return "HTTP 404" in text or "HTTP 410" in text


def _safe_post(
    poster: Callable[..., dict[str, Any]],
    channel_id: str,
    token: str,
    content: str,
    *,
    message_id: str = "",
) -> str:
    safe_content = discord_safe(redact_secrets(content)).strip()
    payload: dict[str, Any] = {
        "content": safe_content,
        "allowed_mentions": {"parse": []},
    }
    if is_discord_id(message_id):
        payload["message_reference"] = {
            "message_id": message_id,
            "fail_if_not_exists": False,
        }
    receipt = poster(channel_id, token, payload)
    return str(receipt.get("id") or "") if isinstance(receipt, dict) else ""


def handle_release_watch_request(
    config: Config,
    store: Store | None,
    message: dict,
    *,
    thread_pr_numbers: Sequence[int] = (),
    pull_fetcher: Callable[[str, int, str | None], dict[str, Any]] | None = None,
    github_releases_fetcher: Callable[[str], list[dict]] | None = None,
    release_compare_fetcher: Callable[[str, str, str], dict[str, Any]] | None = None,
    message_poster: Callable[..., dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Deterministically register a PR release watch (or reply immediately if already shipped)."""
    channel_id = str(message.get("channel_id") or "").strip()
    message_id = str(message.get("id") or "").strip()
    requester_id = str((message.get("author") or {}).get("id") or "").strip()
    if not channel_id:
        return {"status": "ignored", "reason": "missing_channel"}

    if store is not None and is_discord_id(message_id):
        try:
            if store.has_support_reply(message_id):
                return {"status": "ignored", "reason": "already_replied"}
        except Exception:
            logging.warning("Could not check reply dedupe for release watch message %s", message_id)

    repo = config.github_repository
    resolved_thread_prs = list(thread_pr_numbers)
    if not resolved_thread_prs and store is not None and is_discord_id(channel_id):
        try:
            rows = store.review_threads_by_discord(channel_id)
            resolved_thread_prs = [
                int(row["number"])
                for row in rows
                if str(row.get("repository") or "").lower() == repo.lower()
            ]
        except Exception:
            logging.debug("Could not look up thread PRs for %s", channel_id, exc_info=True)

    numbers = extract_watch_pr_numbers(message, repo, thread_pr_numbers=resolved_thread_prs)
    poster = message_poster or _api.post_message
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    now_iso = iso(moment)

    if not numbers:
        reply_text = "Which PR number should I watch for a release?"
        posted_id = _safe_post(poster, channel_id, config.discord_token, reply_text, message_id=message_id)
        if store is not None and is_discord_id(message_id):
            try:
                store.record_support_reply(
                    message_id,
                    channel_id,
                    action="release_watch_ask_pr",
                    posted_message_id=posted_id,
                    replied_at=now_iso,
                )
            except Exception:
                logging.warning("Could not record release watch dedupe for message %s", message_id)
        return {
            "status": "needs_pr",
            "numbers": [],
            "content": reply_text,
            "posted_message_id": posted_id,
        }

    token = config.effective_github_token
    fetch_pr = pull_fetcher or _api.fetch_pull_request
    fetch_gh_rels = github_releases_fetcher or (lambda r: _api.fetch_recent_releases(r, token, limit=30))
    fetch_cmp = release_compare_fetcher or (lambda r, base, head: _api.fetch_release_compare(r, base, head, token))

    stable_releases_loaded = False
    stable_releases: list[dict] = []

    def _get_stable_releases() -> list[dict]:
        nonlocal stable_releases_loaded, stable_releases
        if not stable_releases_loaded:
            stable_releases_loaded = True
            try:
                raw_rels = list(fetch_gh_rels(repo) or [])
            except Exception as error:
                logging.debug("Could not fetch GitHub releases during watch registration: %s", error)
                raw_rels = []
            stable_releases = filter_stable_releases(raw_rels)
        return stable_releases

    reply_lines: list[str] = []
    outcomes: list[dict[str, Any]] = []

    for pr_number in numbers[:MAX_WATCH_PRS]:
        pull: dict[str, Any] | None = None
        pr_not_found = False
        try:
            pull = fetch_pr(repo, pr_number, token)
        except Exception as error:
            if _is_not_found_error(error):
                pr_not_found = True
            else:
                logging.warning("Release watch PR metadata lookup failed for %s#%s: %s", repo, pr_number, error)

        if pr_not_found:
            reply_lines.append(f"Couldn't find PR #{pr_number} in {repo}.")
            outcomes.append({"pr_number": pr_number, "action": "not_found"})
            continue

        is_merged = bool(pull.get("merged")) if isinstance(pull, dict) else False
        pr_state = str(pull.get("state") or "").strip().lower() if isinstance(pull, dict) else ""
        merge_sha = str(pull.get("merge_commit_sha") or "").strip() if (isinstance(pull, dict) and is_merged) else ""
        merged_at_str = str(pull.get("merged_at") or "").strip() if (isinstance(pull, dict) and is_merged) else ""
        try:
            merged_dt = parse_time(merged_at_str) if merged_at_str else None
        except ValueError:
            merged_dt = None

        if isinstance(pull, dict) and not is_merged and pr_state == "closed":
            reply_lines.append(
                f"#{pr_number} is closed without being merged. If it gets reopened or merged, ping me again and I'll watch it for a release."
            )
            outcomes.append({"pr_number": pr_number, "action": "closed_unmerged"})
            continue

        if is_merged:
            found = find_pr_in_stable_releases(
                _get_stable_releases(),
                repo,
                pr_number,
                merged_dt,
                merge_commit_sha=merge_sha,
                store=store,
                compare_fetcher=fetch_cmp,
                now_iso=now_iso,
            )
            if found is not None:
                tag, url = found
                if store is not None:
                    existing = store.get_release_watch(repo, pr_number, channel_id)
                    if existing is not None and not existing.get("notified_at"):
                        store.mark_release_watch_notified(
                            repo,
                            pr_number,
                            channel_id,
                            notified_tag=tag,
                            notified_at=now_iso,
                        )
                reply_lines.append(f"#{pr_number} already shipped in {tag} ({url}).")
                outcomes.append({
                    "pr_number": pr_number,
                    "action": "already_released",
                    "tag": tag,
                    "url": url,
                })
                continue

        existing_watch = store.get_release_watch(repo, pr_number, channel_id) if store is not None else None
        already_pending = bool(existing_watch is not None and not existing_watch.get("notified_at"))
        if store is not None:
            store.upsert_release_watch(
                repo,
                pr_number,
                channel_id,
                requester_id=requester_id,
                merge_commit_sha=merge_sha,
                merged_at=merged_at_str or None,
                created_at=now_iso,
            )

        if already_pending:
            if isinstance(pull, dict) and not is_merged:
                reply_lines.append(
                    f"Already watching #{pr_number} in this thread, I'll reply here once it merges and ships in a stable LiteLLM release."
                )
            else:
                reply_lines.append(
                    f"Already watching #{pr_number} in this thread, I'll reply here when it ships in a stable LiteLLM release."
                )
            outcomes.append({"pr_number": pr_number, "action": "already_watching"})
        elif isinstance(pull, dict) and not is_merged:
            reply_lines.append(
                f"Got it, I'll watch #{pr_number} and reply here once it merges and ships in a stable LiteLLM release."
            )
            outcomes.append({"pr_number": pr_number, "action": "watching_open"})
        else:
            reply_lines.append(
                f"Got it, I'll reply here when #{pr_number} ships in a stable LiteLLM release."
            )
            outcomes.append({"pr_number": pr_number, "action": "watching"})

    reply_text = discord_safe(redact_secrets("\n".join(reply_lines).strip()))
    posted_id = _safe_post(poster, channel_id, config.discord_token, reply_text, message_id=message_id)

    if store is not None and is_discord_id(message_id):
        try:
            store.record_support_reply(
                message_id,
                channel_id,
                action="release_watch",
                posted_message_id=posted_id,
                replied_at=now_iso,
            )
        except Exception:
            logging.warning("Could not record release watch dedupe for message %s", message_id)

    return {
        "status": "replied",
        "numbers": numbers,
        "outcomes": outcomes,
        "content": reply_text,
        "posted_message_id": posted_id,
    }
