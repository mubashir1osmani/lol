"""Read-only GitHub context for a pull-request pre-review.

This module never approves, merges, or comments. The only GitHub write in the
process remains the optional contributor-role invite, which is not called here.
"""

import base64
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import quote

from aria.core.api import GITHUB_API, fetch_pull_diff, github_get_json, github_graphql
from aria.pr_review.reviews import extract_pr_template_kept_lines, is_clean_merge_diff

_SHA = re.compile(r"[0-9a-f]{40}")
_PR_TEMPLATE_PATHS = (
    ".github/PULL_REQUEST_TEMPLATE/general.md",
    ".github/pull_request_template.md",
)
_PR_TEMPLATE_CACHE: dict[tuple[str, str], tuple[str, ...]] = {}

_QUERY = """
query ReviewThreads($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        nodes {
          isResolved
          isOutdated
          path
          comments(first: 10) {
            nodes {
              author { login }
              body
              commit { oid }
              line
              originalLine
            }
          }
        }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""


@dataclass
class Snapshot:
    number: int
    title: str
    head_sha: str
    draft: bool
    merged: bool
    state: str
    mergeable: bool | None
    mergeable_state: str | None
    author_login: str
    author_id: int
    author_association: str = ""
    base_sha: str = ""
    merged_at: str = ""
    updated_at: str = ""
    reviews: list = field(default_factory=list)
    comments: list = field(default_factory=list)
    threads: list | None = None
    check_runs: list | None = None
    combined_state: str | None = None
    workflow_runs: list | None = None
    equivalent_head_shas: tuple[str, ...] = ()
    pr_template_kept_lines: tuple[str, ...] = ()
    diff: str = ""
    body: str = ""


def _pages(url: str, token: str | None, label: str) -> list:
    items: list = []
    page = 1
    while page <= 10:
        payload = github_get_json(f"{url}?per_page=100&page={page}", token, pace=True)
        if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
            raise RuntimeError(f"GitHub returned an unexpected {label} response")
        items.extend(payload)
        if len(payload) < 100:
            return items
        page += 1
    return items


def _pull(repository: str, number: int, token: str | None) -> dict:
    url = f"{GITHUB_API}/repos/{repository}/pulls/{number}"
    pull = github_get_json(url, token, pace=True)
    if not isinstance(pull, dict) or pull.get("number") != number:
        raise RuntimeError("GitHub returned an unexpected pull-request response")
    if pull.get("mergeable") is None and pull.get("state") == "open":
        pull = github_get_json(url, token, pace=True)
        if not isinstance(pull, dict) or pull.get("number") != number:
            raise RuntimeError("GitHub returned an unexpected pull-request response")
    return pull


def _bool_or_none(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _check_runs(repository: str, sha: str, token: str | None) -> list:
    if not _SHA.fullmatch(sha):
        raise ValueError("Unexpected commit sha")
    runs: list = []
    page = 1
    while page <= 5:
        payload = github_get_json(
            f"{GITHUB_API}/repos/{repository}/commits/{sha}/check-runs?per_page=100&page={page}",
            token,
            pace=True,
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("check_runs"), list):
            raise RuntimeError("GitHub returned an unexpected check-runs response")
        runs.extend(item for item in payload["check_runs"] if isinstance(item, dict))
        if len(payload["check_runs"]) < 100:
            return runs
        page += 1
    return runs


def _workflow_runs(repository: str, sha: str, token: str | None) -> list:
    if not _SHA.fullmatch(sha):
        raise ValueError("Unexpected commit sha")
    payload = github_get_json(
        f"{GITHUB_API}/repos/{repository}/actions/runs?head_sha={sha}&per_page=100",
        token,
        pace=True,
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("workflow_runs"), list):
        raise RuntimeError("GitHub returned an unexpected workflow-runs response")
    return [item for item in payload["workflow_runs"] if isinstance(item, dict)]


def _combined_state(repository: str, sha: str, token: str | None) -> str | None:
    """Commit statuses only. Empty status lists are ignored so check runs can stand alone."""
    if not _SHA.fullmatch(sha):
        raise ValueError("Unexpected commit sha")
    payload = github_get_json(f"{GITHUB_API}/repos/{repository}/commits/{sha}/status", token, pace=True)
    if not isinstance(payload, dict):
        raise RuntimeError("GitHub returned an unexpected status response")
    if payload.get("total_count") == 0:
        return None
    state = payload.get("state")
    if state in {"success", "pending", "failure", "error"}:
        return state
    return None


def _equivalent_head_shas(
    repository: str,
    number: int,
    head_sha: str,
    base_sha: str,
    token: str | None,
) -> tuple[str, ...]:
    """Return prior PR head SHAs that are diff-equivalent to head_sha across a clean base merge."""
    if not (_SHA.fullmatch(head_sha) and _SHA.fullmatch(base_sha)):
        return ()
    commits = github_get_json(
        f"{GITHUB_API}/repos/{repository}/pulls/{number}/commits?per_page=100",
        token,
        pace=True,
    )
    if not isinstance(commits, list) or not commits:
        return ()
    head_commit = next(
        (c for c in reversed(commits) if isinstance(c, dict) and c.get("sha") == head_sha),
        None,
    )
    if not isinstance(head_commit, dict):
        return ()
    parents = [
        p.get("sha")
        for p in (head_commit.get("parents") or [])
        if isinstance(p, dict) and isinstance(p.get("sha"), str) and _SHA.fullmatch(p["sha"])
    ]
    if len(parents) < 2:
        return ()
    commit_shas = {c.get("sha") for c in commits if isinstance(c, dict) and isinstance(c.get("sha"), str)}
    pr_parents = [sha for sha in parents if sha != base_sha and sha in commit_shas]
    if not pr_parents:
        pr_parents = [sha for sha in parents if sha != base_sha][:1]
    equivalent: list[str] = []
    head_compare = github_get_json(
        f"{GITHUB_API}/repos/{repository}/compare/{base_sha}...{head_sha}",
        token,
        pace=True,
    )
    head_files = head_compare.get("files") if isinstance(head_compare, dict) else None
    if not isinstance(head_files, list):
        return ()
    for parent_sha in pr_parents[:2]:
        parent_compare = github_get_json(
            f"{GITHUB_API}/repos/{repository}/compare/{base_sha}...{parent_sha}",
            token,
            pace=True,
        )
        parent_files = parent_compare.get("files") if isinstance(parent_compare, dict) else None
        if is_clean_merge_diff(parent_files, head_files):
            equivalent.append(parent_sha)
    return tuple(equivalent)


def _pr_template_kept_lines(repository: str, base_sha: str, token: str | None) -> tuple[str, ...]:
    if not _SHA.fullmatch(base_sha):
        return ()
    cache_key = (repository.lower(), base_sha)
    if cache_key in _PR_TEMPLATE_CACHE:
        return _PR_TEMPLATE_CACHE[cache_key]
    kept: list[str] = []
    for rel_path in _PR_TEMPLATE_PATHS:
        try:
            quoted = quote(rel_path, safe="/")
            payload = github_get_json(
                f"{GITHUB_API}/repos/{repository}/contents/{quoted}?ref={base_sha}",
                token,
                pace=True,
            )
        except Exception:
            continue
        if not isinstance(payload, dict) or payload.get("encoding") != "base64":
            continue
        raw_content = payload.get("content")
        if not isinstance(raw_content, str):
            continue
        try:
            text = base64.b64decode(raw_content, validate=False).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            continue
        for line in extract_pr_template_kept_lines(text):
            if line not in kept:
                kept.append(line)
        if kept:
            break
    result = tuple(kept)
    if len(_PR_TEMPLATE_CACHE) >= 32:
        _PR_TEMPLATE_CACHE.clear()
    _PR_TEMPLATE_CACHE[cache_key] = result
    return result


def _threads(repository: str, number: int, token: str | None) -> list | None:
    owner, _, name = repository.partition("/")
    if not owner or not name:
        return None
    threads: list = []
    cursor = None
    for _page in range(5):
        try:
            payload = github_graphql(token, _QUERY, {
                "owner": owner,
                "name": name,
                "number": number,
                "cursor": cursor,
            })
        except Exception as error:
            logging.warning("Review thread resolution for #%s is unavailable: %s", number, error)
            return None
        if not isinstance(payload, dict) or payload.get("errors"):
            logging.warning("Review thread resolution for #%s returned no data", number)
            return None
        connection = (
            ((payload.get("data") or {}).get("repository") or {}).get("pullRequest") or {}
        ).get("reviewThreads") or {}
        nodes = connection.get("nodes")
        if not isinstance(nodes, list):
            return None
        threads.extend(node for node in nodes if isinstance(node, dict))
        page_info = connection.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            return threads
        cursor = page_info.get("endCursor")
        if not isinstance(cursor, str) or not cursor:
            return threads
    return threads


def _diff(repository: str, number: int, token: str | None) -> str:
    try:
        text = fetch_pull_diff(repository, number, token)
    except Exception as error:
        logging.warning("Diff for #%s is unavailable: %s", number, error)
        return ""
    if len(text) > 300_000:
        return text[:300_000] + "\n(diff truncated before review)\n"
    return text


def _resolve_pinned_head_sha(repository: str, number: int, pinned_head_sha: str, token: str | None) -> str:
    """Verify ``pinned_head_sha`` is in PR ``number``'s commit list and return its full 40-char SHA."""
    candidate = (pinned_head_sha or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{7,40}", candidate):
        raise ValueError(f"Invalid pinned head_sha: {pinned_head_sha!r}")
    commits = _pages(f"{GITHUB_API}/repos/{repository}/pulls/{number}/commits", token, "commits")
    matches = [
        str(c.get("sha") or "").strip().lower()
        for c in commits
        if isinstance(c, dict) and str(c.get("sha") or "").strip().lower().startswith(candidate)
    ]
    if not matches:
        raise ValueError(f"Pinned head_sha {pinned_head_sha!r} is not in PR #{number} commit list")
    if len(matches) > 1:
        exact = [m for m in matches if m == candidate]
        if len(exact) == 1:
            return exact[0]
        raise ValueError(f"Pinned head_sha {pinned_head_sha!r} is ambiguous in PR #{number} commit list")
    return matches[0]


def gather_snapshot(
    repository: str,
    number: int,
    token: str | None,
    *,
    pinned_head_sha: str | None = None,
) -> Snapshot:
    """Fetch the pull request, bot reviews, CI, Actions runs, and clean-merge state. Reads only."""
    pull = _pull(repository, number, token)
    user = pull.get("user") if isinstance(pull.get("user"), dict) else {}
    login = user.get("login") if isinstance(user.get("login"), str) else ""
    author_id = user.get("id") if isinstance(user.get("id"), int) else 0
    author_association = pull.get("author_association") if isinstance(pull.get("author_association"), str) else ""
    head = pull.get("head") if isinstance(pull.get("head"), dict) else {}
    sha = head.get("sha") if isinstance(head.get("sha"), str) else ""
    if pinned_head_sha:
        sha = _resolve_pinned_head_sha(repository, number, pinned_head_sha, token)
    base = pull.get("base") if isinstance(pull.get("base"), dict) else {}
    base_sha = base.get("sha") if isinstance(base.get("sha"), str) else ""
    title = pull.get("title") if isinstance(pull.get("title"), str) else ""
    body = pull.get("body") if isinstance(pull.get("body"), str) else ""
    merged_at = pull.get("merged_at") if isinstance(pull.get("merged_at"), str) else ""
    updated_at = pull.get("updated_at") if isinstance(pull.get("updated_at"), str) else ""
    merged = pull.get("merged") is True or bool(merged_at)
    state = pull.get("state") if pull.get("state") in {"open", "closed"} else "closed"
    draft = pull.get("draft") is True
    mergeable_state = pull.get("mergeable_state") if isinstance(pull.get("mergeable_state"), str) else None
    snapshot = Snapshot(
        number=number,
        title=title,
        head_sha=sha,
        draft=draft,
        merged=merged,
        state=state,
        mergeable=_bool_or_none(pull.get("mergeable")),
        mergeable_state=mergeable_state,
        author_login=login,
        author_id=author_id,
        author_association=author_association,
        base_sha=base_sha if re.fullmatch(r"[0-9a-f]{40}", base_sha) else "",
        merged_at=merged_at,
        updated_at=updated_at,
        body=body,
    )
    if merged or state != "open":
        return snapshot
    if not _SHA.fullmatch(sha):
        raise RuntimeError("GitHub pull request is missing a head sha")
    base_url = f"{GITHUB_API}/repos/{repository}/pulls/{number}"
    snapshot.reviews = _pages(f"{base_url}/reviews", token, "reviews")
    snapshot.comments = _pages(f"{base_url}/comments", token, "comments")
    snapshot.threads = _threads(repository, number, token)
    try:
        snapshot.check_runs = _check_runs(repository, sha, token)
    except Exception as error:
        logging.warning("Check runs for #%s are unavailable: %s", number, error)
        snapshot.check_runs = None
    try:
        snapshot.combined_state = _combined_state(repository, sha, token)
    except Exception as error:
        logging.warning("Combined status for #%s is unavailable: %s", number, error)
        snapshot.combined_state = None
    try:
        snapshot.workflow_runs = _workflow_runs(repository, sha, token)
    except Exception as error:
        logging.warning("Workflow runs for #%s are unavailable: %s", number, error)
        snapshot.workflow_runs = None
    if snapshot.base_sha:
        try:
            snapshot.equivalent_head_shas = _equivalent_head_shas(
                repository, number, sha, snapshot.base_sha, token,
            )
        except Exception as error:
            logging.warning("Clean-merge commit check for #%s is unavailable: %s", number, error)
            snapshot.equivalent_head_shas = ()
        try:
            snapshot.pr_template_kept_lines = _pr_template_kept_lines(repository, snapshot.base_sha, token)
        except Exception as error:
            logging.warning("PR template lookup for #%s is unavailable: %s", number, error)
            snapshot.pr_template_kept_lines = ()
    # The full unified diff is not shown to the model. File patches are read
    # one path at a time via pr_hunks / symbol.
    return snapshot
