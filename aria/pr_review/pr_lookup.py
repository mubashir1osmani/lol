"""Find which BerriAI/litellm PR a Discord review ask is about from the surrounding conversation.

Used before Aria ever replies "which pr?". Sources, most specific first:

1. the message itself (content + embeds),
2. the message it replies to,
3. existing ``review_threads`` records for this thread / channel message,
4. the thread starter (parent channel or in-thread for forum posts) and recent thread history,
   including Aria's own earlier messages and GitHub link embeds,
5. for a plain channel message, the channel's recent messages,
6. the thread name.

References accepted: full GitHub pull URLs, short ``BerriAI/litellm/pull/N``, ``litellm/pull/N``,
``litellm#N`` and GitHub embed titles (``Pull Request #N · BerriAI/litellm``) are strong; bare
``#N`` / ``PR N`` / ``pull N`` are weak and only used when Aria is being asked for a review (the
whole guild is LiteLLM's, so a bare PR number in a review ask means a litellm PR). Before choosing
a bare-number candidate, Aria verifies via GitHub that ``N`` is a pull request (not an issue) and
caches the result; on GitHub API failure, it falls back to accepting the candidate.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from aria.core.config import Config, is_discord_id
from aria.pr_review.reviews import MAX_PRS_PER_MESSAGE

_MIN_BARE_PR = 100  # ignore "#1"/"pr 2" style noise; litellm PRs are 5 digits
_MAX_PR = 10_000_000
_PR_VERIFY_TRUE_TTL = 3600.0
_PR_VERIFY_ISSUE_TTL = 3600.0
_PR_VERIFY_NOT_FOUND_TTL = 300.0
_PR_VERIFY_CACHE_MAX = 1024
_MAX_VERIFY_CALLS_PER_LOOKUP = 15

_pr_verify_lock = threading.Lock()
_pr_verify_cache: dict[tuple[str, int], tuple[bool, float]] = {}


def clear_pr_verify_cache() -> None:
    """Clear cached bare-number GitHub PR verification results (test helper)."""
    with _pr_verify_lock:
        _pr_verify_cache.clear()


def _cache_get(key: tuple[str, int], now_ts: float) -> bool | None:
    with _pr_verify_lock:
        entry = _pr_verify_cache.get(key)
        if entry is None:
            return None
        is_pr, expires_at = entry
        if expires_at > now_ts:
            return is_pr
        _pr_verify_cache.pop(key, None)
        return None


def _cache_set(key: tuple[str, int], value: bool, ttl: float, now_ts: float) -> None:
    with _pr_verify_lock:
        if len(_pr_verify_cache) >= _PR_VERIFY_CACHE_MAX and key not in _pr_verify_cache:
            expired = [k for k, (_v, exp) in _pr_verify_cache.items() if exp <= now_ts]
            for k in expired:
                _pr_verify_cache.pop(k, None)
            if len(_pr_verify_cache) >= _PR_VERIFY_CACHE_MAX:
                _pr_verify_cache.pop(next(iter(_pr_verify_cache)), None)
        _pr_verify_cache[key] = (value, now_ts + ttl)


def _is_not_found_error(error: Exception) -> bool:
    cause = getattr(error, "__cause__", None)
    for err in (error, cause):
        code = getattr(err, "code", None)
        if code in {404, 410}:
            return True
    text = str(error)
    return "HTTP 404" in text or "HTTP 410" in text


def verify_pull_request(
    repository: str,
    number: int,
    token: str | None,
    *,
    github_get: Callable | None = None,
    now: Callable[[], float] | None = None,
) -> bool | None:
    """Verify via GitHub's issues API that ``number`` is a pull request in ``repository``.

    Returns ``True`` for a confirmed PR, ``False`` for a non-PR issue or 404/410, and ``None``
    on API/network errors (not cached, so callers fall back to accepting the candidate).
    """
    from aria.core import api as _api

    clock = now or time.monotonic
    cache_key = (repository.lower(), int(number))
    cached = _cache_get(cache_key, clock())
    if cached is not None:
        return cached

    getter = github_get or _api.github_get_json
    url = f"{_api.GITHUB_API}/repos/{repository}/issues/{int(number)}"
    try:
        if getter is _api.github_get_json:
            payload: Any = getter(url, token, pace=False, attempts=1, timeout=5.0, max_retry_delay=0.0)
        else:
            payload = getter(url, token)
    except Exception as error:
        if _is_not_found_error(error):
            logging.info("Bare candidate #%s not found in %s; skipping", number, repository)
            _cache_set(cache_key, False, _PR_VERIFY_NOT_FOUND_TTL, clock())
            return False
        logging.warning(
            "Could not verify bare candidate #%s in %s via GitHub API (accepting as fallback): %s",
            number,
            repository,
            error,
        )
        return None

    if not isinstance(payload, dict):
        logging.warning(
            "Unexpected GitHub response verifying bare candidate #%s in %s (accepting as fallback)",
            number,
            repository,
        )
        return None
    payload_num = payload.get("number")
    if payload_num is not None and payload_num != int(number):
        logging.warning(
            "Mismatched GitHub issue number %r for bare candidate #%s in %s (accepting as fallback)",
            payload_num,
            number,
            repository,
        )
        return None
    if isinstance(payload.get("pull_request"), dict):
        _cache_set(cache_key, True, _PR_VERIFY_TRUE_TTL, clock())
        return True
    if not payload or (
        payload_num is None
        and not any(key in payload for key in ("id", "title", "state", "html_url"))
    ):
        logging.warning(
            "Incomplete GitHub response verifying bare candidate #%s in %s (accepting as fallback)",
            number,
            repository,
        )
        return None
    logging.info("Bare candidate #%s in %s is an issue, not a pull request; skipping", number, repository)
    _cache_set(cache_key, False, _PR_VERIFY_ISSUE_TTL, clock())
    return False


_URL_RE = re.compile(r"https?://[^\s<>`\"']+", re.IGNORECASE)
_URL_TRAILING_PUNCT = ".,;!?:)]}'\"`*_~"


def _repo_patterns(repository: str) -> list[re.Pattern[str]]:
    owner, _, name = repository.partition("/")
    o, n = re.escape(owner), re.escape(name)
    return [
        # github.com/BerriAI/litellm/pull/123 (no scheme)
        re.compile(
            rf"(?i)(?<![A-Za-z0-9_/.\\@-])(?:www\.)?github\.com/{o}/{n}/pull/([1-9][0-9]{{0,7}})"
            r"(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
        ),
        # BerriAI/litellm/pull/123 or litellm/pull/123
        re.compile(
            rf"(?i)(?<![A-Za-z0-9_/.\\-])(?:{o}/)?{n}/pull/([1-9][0-9]{{0,7}})"
            r"(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
        ),
        # BerriAI/litellm#123, litellm#123
        re.compile(rf"(?i)(?<![A-Za-z0-9_/.\\-])(?:{o}/)?{n}#([1-9][0-9]{{0,7}})\b"),
        # GitHub unfurl title: "... · Pull Request #123 · BerriAI/litellm"
        re.compile(rf"(?i)pull request #([1-9][0-9]{{0,7}})\b[^\n]{{0,80}}{o}/{n}"),
    ]


# Bare "pull/123" (optional /files, /commits, /checks), never inside file paths or other-repo URLs.
_PULL_SHORTHAND_RE = re.compile(
    r"(?i)(?<![<A-Za-z0-9_/.\\-])pull/([1-9][0-9]{0,7})(?:/(?:files|commits|checks))?(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
)
# "#123", "pr 123", "PR #123", "pull 123", "pull request 123"; never Discord "<#channel>" mentions.
_BARE_RE = re.compile(r"(?i)(?<![<A-Za-z0-9_/#])(?:#|\b(?:pr|pull(?:\s+request)?)\s*#?\s*)([1-9][0-9]{0,7})\b")


def message_text(message: dict) -> str:
    """Content plus embed url/title/description (GitHub link unfurls carry the PR there)."""
    parts = [str(message.get("content") or "")]
    for embed in message.get("embeds") or ():
        if isinstance(embed, dict):
            for key in ("url", "title", "description"):
                if embed.get(key):
                    parts.append(str(embed[key]))
    return "\n".join(parts)


def find_pr_references(text: str, repository: str, *, allow_bare: bool) -> list[tuple[int, bool]]:
    """Ordered ``(number, strong)`` PR references in ``text`` (deduplicated, first form wins)."""
    raw_text = text or ""
    hits: list[tuple[int, int, bool]] = []
    mask_chars = list(raw_text)
    for match in _URL_RE.finditer(raw_text):
        cleaned = match.group(0).rstrip(_URL_TRAILING_PUNCT)
        end = match.start() + len(cleaned)
        for idx in range(match.start(), end):
            mask_chars[idx] = " "
        try:
            url = urlsplit(cleaned)
        except ValueError:
            continue
        if url.hostname not in {"github.com", "www.github.com"} or url.username or url.password:
            continue
        path_match = re.fullmatch(r"/([^/]+/[^/]+)/pull/([1-9][0-9]{0,7})(?:/.*)?", url.path)
        if path_match and path_match[1].lower() == repository.lower():
            hits.append((match.start(), int(path_match[2]), True))

    masked_text = "".join(mask_chars)
    for pattern in _repo_patterns(repository):
        for match in pattern.finditer(masked_text):
            hits.append((match.start(), int(match.group(1)), True))
    if allow_bare:
        for match in _PULL_SHORTHAND_RE.finditer(masked_text):
            num = int(match.group(1))
            if 1 <= num < _MAX_PR:
                hits.append((match.start(), num, False))
        for match in _BARE_RE.finditer(masked_text):
            num = int(match.group(1))
            if _MIN_BARE_PR <= num < _MAX_PR:
                hits.append((match.start(), num, False))
    hits.sort(key=lambda item: item[0])
    out: list[tuple[int, bool]] = []
    seen: dict[int, int] = {}
    for _pos, num, strong in hits:
        if num in seen:
            if strong and not out[seen[num]][1]:
                out[seen[num]] = (num, True)
            continue
        seen[num] = len(out)
        out.append((num, strong))
    return out


@dataclass(frozen=True)
class PRCandidate:
    number: int
    source: str
    message_id: str = ""
    author_id: str = ""
    strong: bool = False
    recency: int = 0  # 0 = newest; larger = older


@dataclass
class PRLookup:
    numbers: list[int] = field(default_factory=list)
    source: str = ""
    candidates: list[PRCandidate] = field(default_factory=list)
    ambiguous: bool = False

    @property
    def candidate_numbers(self) -> list[int]:
        seen: list[int] = []
        for cand in self.candidates:
            if cand.number not in seen:
                seen.append(cand.number)
        return seen


def ambiguous_reply(numbers: list[int]) -> str:
    listed = ", ".join(f"#{n}" for n in numbers[:5])
    return f"which pr should i review? i see {listed} in this convo. reply with the number or the pull url."


def lookup_conversation_prs(
    config: Config,
    message: dict,
    *,
    store=None,
    fetch_recent: Callable | None = None,
    fetch_one: Callable | None = None,
    fetch_chan: Callable | None = None,
    verify_pr: Callable[[str, int, str | None], bool | None] | None = None,
    github_get: Callable | None = None,
    history_limit: int = 50,
    max_prs: int = MAX_PRS_PER_MESSAGE,
) -> PRLookup:
    """Resolve the PR(s) a review ask refers to. Never raises; Discord read failures are logged."""
    from aria.core import api as _api

    fetch_recent = fetch_recent or _api.fetch_recent_messages
    fetch_one = fetch_one or _api.fetch_message
    fetch_chan = fetch_chan or _api.fetch_channel
    repo = config.github_repository
    token = config.discord_token or ""
    gh_token = config.effective_github_token
    channel_id = str(message.get("channel_id") or "")
    parent_id = str(message.get("parent_id") or "")
    message_id = str(message.get("id") or "")
    requester = str((message.get("author") or {}).get("id") or "")
    is_thread = bool(parent_id) or bool(message.get("is_thread"))
    bare_decisions: dict[int, bool] = {}
    verify_calls = 0

    def _accept_bare(number: int) -> bool:
        nonlocal verify_calls
        if number in bare_decisions:
            return bare_decisions[number]
        if verify_pr is None:
            cached = _cache_get((repo.lower(), int(number)), time.monotonic())
            if cached is not None:
                bare_decisions[number] = cached
                return cached
        if verify_calls >= _MAX_VERIFY_CALLS_PER_LOOKUP:
            logging.warning(
                "Reached bare PR verification limit (%s) in %s; accepting #%s as fallback",
                _MAX_VERIFY_CALLS_PER_LOOKUP,
                channel_id or "unknown",
                number,
            )
            bare_decisions[number] = True
            return True
        verify_calls += 1
        if verify_pr is not None:
            try:
                verdict = verify_pr(repo, number, gh_token)
            except Exception as error:
                logging.warning(
                    "Could not verify bare candidate #%s in %s (accepting as fallback): %s",
                    number,
                    repo,
                    error,
                )
                verdict = None
        else:
            verdict = verify_pull_request(repo, number, gh_token, github_get=github_get)
        accepted = True if verdict is None else bool(verdict)
        bare_decisions[number] = accepted
        return accepted

    def _explicit(msg: dict | None, source: str) -> PRLookup | None:
        if not isinstance(msg, dict):
            return None
        refs = find_pr_references(message_text(msg), repo, allow_bare=True)
        if not refs:
            return None
        kept = [(n, s) for n, s in refs if s or _accept_bare(n)]
        if not kept:
            return None
        cands = [PRCandidate(n, source, str(msg.get("id") or ""), requester, s) for n, s in kept]
        return PRLookup([n for n, _ in kept][:max_prs], source, cands)

    # 1. The ask itself.
    found = _explicit(message, "message")
    if found:
        return found

    # 2. The message it replies to.
    ref = message.get("message_reference") if isinstance(message.get("message_reference"), dict) else {}
    ref_msg = message.get("referenced_message") if isinstance(message.get("referenced_message"), dict) else None
    ref_id = str((ref or {}).get("message_id") or "")
    if ref_msg is None and token and is_discord_id(ref_id):
        ref_channel = str((ref or {}).get("channel_id") or channel_id)
        try:
            ref_msg = fetch_one(ref_channel, ref_id, token)
        except Exception as error:
            logging.warning("Could not read replied-to message %s for PR lookup: %s", ref_id, error)
    found = _explicit(ref_msg, "reply")
    if found:
        return found

    # 3. Existing records for this thread / message.
    if store is not None and is_discord_id(channel_id):
        try:
            rows = [r for r in store.review_threads_by_discord(channel_id) if r["repository"].lower() == repo.lower()]
        except Exception as error:
            logging.warning("Could not read stored review threads for %s during PR lookup: %s", channel_id, error)
            rows = []
        if rows:
            nums = [int(r["number"]) for r in rows][:max_prs]
            return PRLookup(nums, "review_threads", [PRCandidate(n, "review_threads", strong=True) for n in nums])

    if not token or not is_discord_id(channel_id):
        return PRLookup()

    # 4/5. Conversation history (thread or channel), newest first; includes Aria's own messages.
    history_msgs: list[dict] = []
    try:
        history_msgs = [m for m in fetch_recent(channel_id, token, limit=history_limit) if isinstance(m, dict)]
    except Exception as error:
        logging.warning(
            "Could not read recent messages in %s for PR lookup (needs Read Message History): %s",
            channel_id,
            error,
        )
    history_msgs = [m for m in history_msgs if str(m.get("id") or "") != message_id]
    starter: dict | None = None
    if is_thread:
        for chan in (parent_id, channel_id):
            if not is_discord_id(chan):
                continue
            try:
                fetched = fetch_one(chan, channel_id, token)
            except Exception as error:
                logging.debug("No starter message %s in %s for PR lookup: %s", channel_id, chan, error)
                continue
            if isinstance(fetched, dict) and fetched.get("id"):
                starter = fetched
                break
    ordered = list(history_msgs)
    if starter is not None and all(str(m.get("id")) != str(starter.get("id")) for m in ordered):
        ordered.append(starter)  # oldest

    raw_candidates: list[PRCandidate] = []
    for recency, msg in enumerate(ordered):
        author = msg.get("author") or {}
        source = "thread_starter" if msg is starter else ("thread_history" if is_thread else "channel_history")
        for num, strong in find_pr_references(message_text(msg), repo, allow_bare=True):
            raw_candidates.append(
                PRCandidate(num, source, str(msg.get("id") or ""), str(author.get("id") or ""), strong, recency)
            )

    strong_numbers = {cand.number for cand in raw_candidates if cand.strong}
    candidates = [
        cand for cand in raw_candidates
        if cand.strong or cand.number in strong_numbers or _accept_bare(cand.number)
    ]

    if not candidates and is_thread:
        try:
            info = fetch_chan(channel_id, token)
            name = str(info.get("name") or "") if isinstance(info, dict) else ""
        except Exception as error:
            logging.debug("Could not read thread %s metadata for PR lookup: %s", channel_id, error)
            name = ""
        for num, strong in find_pr_references(name, repo, allow_bare=True):
            if strong or _accept_bare(num):
                candidates.append(PRCandidate(num, "thread_name", strong=strong, recency=len(ordered)))

    if not candidates:
        return PRLookup()
    unique: list[int] = []
    for cand in candidates:
        if cand.number not in unique:
            unique.append(cand.number)
    if len(unique) == 1:
        return PRLookup([unique[0]], candidates[0].source, candidates)
    by_requester = [c for c in candidates if requester and c.author_id == requester]
    if by_requester:
        pick = min(by_requester, key=lambda c: c.recency)
        return PRLookup([pick.number], f"{pick.source}:requester_latest", candidates)
    if starter is not None:
        starter_refs = [c for c in candidates if c.source == "thread_starter"]
        if len({c.number for c in starter_refs}) == 1:
            return PRLookup([starter_refs[0].number], "thread_starter", candidates)
    return PRLookup([], "ambiguous", candidates, ambiguous=True)
