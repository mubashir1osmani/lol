from datetime import datetime, timezone
import tempfile
import unittest
from unittest import mock

from aria.core import api as core_api
from aria.core.config import get_config
from aria.core.store import Store
from aria.engagement.coauthors import (
    MAX_COAUTHORS_PER_PR,
    expand_rows_with_coauthors,
    fetch_pr_coauthors,
    is_cherry_pick_message,
    is_excluded_base_branch,
    is_retroactive_credit_message,
    login_from_noreply_email,
    parse_co_authored_by,
)
from aria.engagement.roles_sync import (
    _extract_graphql_pr_coauthors,
    _ingest_community_pull,
    _scan_backfill_window_graphql,
)
from aria.engagement.weekly import _search_merged_pages, community_groups
from tests.test_auto_roles import minimal_roles_env

MERGE_SHA = "0d91e86061ebeb1c6f4dd40a8c55b95d9def84dd"
PR_55433 = {
    "number": 55433,
    "title": "fix(hosted_vllm): calculate rerank query and token costs",
    "html_url": "https://github.com/BerriAI/litellm/pull/55433",
    "merged": True,
    "merged_at": "2026-12-01T19:07:35Z",
    "merge_commit_sha": MERGE_SHA,
    "body": "## Type\n\nBug Fix\n",
    "author_association": "CONTRIBUTOR",
    "user": {"login": "mateo-berri", "id": 277851410, "type": "User"},
}
SQUASH_MESSAGE = """fix(hosted_vllm): calculate rerank query and token costs (#55433)

* fix(hosted_vllm): calculate rerank query and token costs

---------

Co-authored-by: TrungSherlock <trungnguyenquochn2202@gmail.com>
Co-authored-by: Trungsherlock <51025542+Trungsherlock@users.noreply.github.com>
"""
SQUASH_COMMIT = {
    "sha": MERGE_SHA,
    "commit": {
        "message": SQUASH_MESSAGE,
        "author": {
            "name": "Mateo Wang",
            "email": "277851410+mateo-berri@users.noreply.github.com",
        },
        "committer": {"name": "GitHub", "email": "noreply@github.com"},
    },
    "author": {"login": "mateo-berri", "id": 277851410, "type": "User"},
    "committer": {"login": "web-flow", "id": 19864447, "type": "User"},
}


def _search_row(number=55433, login="mateo-berri", user_id=277851410, association="CONTRIBUTOR", **extra):
    row = {
        "number": number,
        "title": "fix(hosted_vllm): calculate rerank query and token costs",
        "url": f"https://github.com/BerriAI/litellm/pull/{number}",
        "login": login,
        "type": "User",
        "user_id": user_id,
        "author_association": association,
        "closed_at": "2026-12-01T19:07:35Z",
    }
    row.update(extra)
    return row


class ParseCoAuthorTests(unittest.TestCase):
    def test_parses_unique_trailers_case_insensitively(self):
        text = (
            "subject\n\n"
            "Co-authored-by: TrungSherlock <trungnguyenquochn2202@gmail.com>\n"
            "Co-Authored-By: Trungsherlock <51025542+Trungsherlock@users.noreply.github.com>\n"
            "Co-authored-by: TrungSherlock <trungnguyenquochn2202@gmail.com>\n"
            "Signed-off-by: someone <a@b.com>\n"
        )
        self.assertEqual(
            parse_co_authored_by(text),
            [
                ("TrungSherlock", "trungnguyenquochn2202@gmail.com"),
                ("Trungsherlock", "51025542+Trungsherlock@users.noreply.github.com"),
            ],
        )
        self.assertEqual(parse_co_authored_by(""), [])
        self.assertEqual(parse_co_authored_by(None), [])

    def test_noreply_email_yields_login_and_optional_id(self):
        self.assertEqual(
            login_from_noreply_email("51025542+Trungsherlock@users.noreply.github.com"),
            ("Trungsherlock", 51025542),
        )
        self.assertEqual(
            login_from_noreply_email("Bytechoreographer@users.noreply.github.com"),
            ("Bytechoreographer", None),
        )
        self.assertEqual(
            login_from_noreply_email("158243242+devin-ai-integration[bot]@users.noreply.github.com"),
            (None, None),
        )
        self.assertEqual(login_from_noreply_email("trungnguyenquochn2202@gmail.com"), (None, None))


class FetchCoAuthorTests(unittest.TestCase):
    def test_squash_merge_trailers_resolve_trungsherlock_and_dedupe(self):
        calls = []

        def getter(url, token, **_kwargs):
            calls.append(url)
            if url.endswith("/pulls/55433"):
                return dict(PR_55433)
            if url.endswith(f"/commits/{MERGE_SHA}"):
                return dict(SQUASH_COMMIT)
            if "/pulls/55433/commits" in url:
                return []
            if "/search/users" in url:
                return {"items": []}
            raise AssertionError(url)

        people = fetch_pr_coauthors("BerriAI/litellm", 55433, "tok", getter=getter)
        self.assertEqual(people, [{"login": "Trungsherlock", "user_id": 51025542, "type": "User"}])
        self.assertTrue(any(url.endswith(f"/commits/{MERGE_SHA}") for url in calls))

    def test_commit_author_email_and_search_fallbacks(self):
        def getter(url, token, **_kwargs):
            if url.endswith("/pulls/10"):
                return {
                    "number": 10,
                    "body": "Co-authored-by: Riley <riley@example.com>\nCo-authored-by: Sam <sam@example.com>\nCo-authored-by: Claude <noreply@anthropic.com>\n",
                    "merge_commit_sha": None,
                }
            if "/pulls/10/commits" in url:
                return [{
                    "commit": {"message": "work", "author": {"name": "Riley", "email": "riley@example.com"}},
                    "author": {"login": "riley-dev", "id": 99, "type": "User"},
                }]
            if "/search/users" in url and "sam%40example.com" in url:
                return {"items": [{"login": "sam-opensource", "id": 77, "type": "User"}]}
            if "/search/users" in url:
                return {"items": []}
            return {}

        people = fetch_pr_coauthors("BerriAI/litellm", 10, "tok", getter=getter, list_pr_commits=True)
        logins = [person["login"] for person in people]
        self.assertEqual(logins, ["riley-dev", "sam-opensource"])

    def test_skips_bot_and_unresolvable_trailers(self):
        def getter(url, token, **_kwargs):
            if url.endswith("/pulls/11"):
                return {
                    "number": 11,
                    "body": "",
                    "merge_commit_sha": "a" * 40,
                }
            if url.endswith("/commits/" + "a" * 40):
                return {
                    "commit": {
                        "message": (
                            "x\n\n"
                            "Co-authored-by: Devin AI <158243242+devin-ai-integration[bot]@users.noreply.github.com>\n"
                            "Co-authored-by: Ghost <ghost@example.com>\n"
                        )
                    }
                }
            if "/search/users" in url:
                return {"items": []}
            if "/pulls/11/commits" in url:
                return []
            return {}

        self.assertEqual(fetch_pr_coauthors("BerriAI/litellm", 11, "tok", getter=getter), [])


class WeeklyCoAuthorGroupingTests(unittest.TestCase):
    def test_community_groups_credits_coauthor_on_staff_pr(self):
        groups = community_groups(
            [
                _search_row(),
                {
                    **_search_row(),
                    "login": "Trungsherlock",
                    "user_id": 51025542,
                    "author_association": "",
                    "is_coauthor": True,
                },
                {
                    **_search_row(number=100, login="maint-alice", user_id=1, association="MEMBER"),
                    "title": "internal",
                },
                {
                    "number": 100,
                    "title": "internal",
                    "url": "https://github.com/BerriAI/litellm/pull/100",
                    "login": "ishaan",
                    "type": "User",
                    "user_id": 9,
                    "author_association": "",
                    "is_coauthor": True,
                },
            ],
            ("ishaan",),
            {51025542: "200000000000000001"},
            org_members=frozenset(),
            org="BerriAI",
        )
        self.assertEqual([group["login"] for group in groups], ["Trungsherlock"])
        self.assertEqual(groups[0]["discord_id"], "200000000000000001")
        self.assertEqual(groups[0]["pulls"][0]["number"], 55433)
        self.assertFalse(groups[0]["first_time"])

    def test_expand_rows_adds_trungsherlock_for_staff_authored_pr(self):
        def getter(url, token, **_kwargs):
            if "/pulls/55433/commits" in url:
                return []
            if url.endswith("/pulls/55433"):
                return dict(PR_55433)
            if url.endswith(f"/commits/{MERGE_SHA}"):
                return dict(SQUASH_COMMIT)
            return {}

        rows = expand_rows_with_coauthors(
            [_search_row()],
            "BerriAI/litellm",
            "tok",
            getter=getter,
            maintainers=(),
            org="BerriAI",
        )
        logins = [(row["login"], row.get("is_coauthor", False), row["number"]) for row in rows]
        self.assertEqual(
            logins,
            [
                ("mateo-berri", False, 55433),
                ("Trungsherlock", True, 55433),
            ],
        )
        groups = community_groups(rows, (), {51025542: "200000000000000001"}, org="BerriAI")
        self.assertEqual([group["login"] for group in groups], ["Trungsherlock"])

    def test_expand_and_groups_keep_community_author_and_add_coauthor(self):
        def getter(url, token, **_kwargs):
            if url.endswith("/pulls/12"):
                return {
                    "number": 12,
                    "body": "Co-authored-by: Pal <111+pal-dev@users.noreply.github.com>\n",
                    "merge_commit_sha": None,
                }
            if "/pulls/12/commits" in url:
                return []
            return {}

        rows = expand_rows_with_coauthors(
            [_search_row(number=12, login="octocat", user_id=5, association="CONTRIBUTOR")],
            "BerriAI/litellm",
            "tok",
            getter=getter,
        )
        groups = community_groups(rows, (), {5: "1", 111: "2"}, org="BerriAI")
        self.assertEqual({group["login"] for group in groups}, {"octocat", "pal-dev"})
        for group in groups:
            self.assertEqual([pull["number"] for pull in group["pulls"]], [12])


class RolesCoAuthorIngestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = get_config(minimal_roles_env(self.temp.name))
        self.store = Store(self.config.roles_db_path)
        self.addCleanup(self.store.close)

    def test_ingest_credits_coauthor_when_pr_author_is_staff(self):
        def pull_fetcher(repo, number, token):
            self.assertEqual(number, 55433)
            return dict(PR_55433)

        def getter(url, token, **_kwargs):
            if url.endswith(f"/commits/{MERGE_SHA}"):
                return dict(SQUASH_COMMIT)
            if "/search/users" in url or "/commits?" in url:
                return {"items": []} if "/search/" in url else []
            return {}

        with mock.patch("aria.engagement.coauthors.github_get_json", side_effect=getter):
            info, excluded = _ingest_community_pull(
                self.config,
                self.store,
                55433,
                org="BerriAI",
                org_members=frozenset(),
                pull_fetcher=pull_fetcher,
                files_fetcher=lambda repo, num, tok: [],
            )
        self.assertFalse(excluded)
        self.assertEqual(info["login"], "Trungsherlock")
        self.assertEqual(info["user_id"], 51025542)
        stored = self.store.get_pull(self.config.github_repository, 55433)
        self.assertEqual(stored["github_login"], "Trungsherlock")
        self.assertEqual(stored["github_user_id"], 51025542)

    def test_ingest_still_skips_staff_author_without_eligible_coauthor(self):
        def pull_fetcher(repo, number, token):
            return {
                "number": 14,
                "merged": True,
                "merged_at": "2026-11-27T12:40:00Z",
                "title": "maint",
                "author_association": "MEMBER",
                "user": {"login": "maint-alice", "id": 503, "type": "User"},
            }

        info, excluded = _ingest_community_pull(
            self.config,
            self.store,
            14,
            org="BerriAI",
            org_members=frozenset(),
            pull_fetcher=pull_fetcher,
            files_fetcher=lambda repo, num, tok: [],
        )
        self.assertTrue(excluded)
        self.assertIsNone(info)
        self.assertIsNone(self.store.get_pull(self.config.github_repository, 14))


class AllowlistCoAuthorReadsTests(unittest.TestCase):
    def test_commit_and_user_search_gets_are_allowed(self):
        from urllib.request import Request
        from aria.core import api

        sha = "0d91e86061ebeb1c6f4dd40a8c55b95d9def84dd"
        api._validate_request(Request(f"https://api.github.com/repos/BerriAI/litellm/commits/{sha}"))
        api._validate_request(Request("https://api.github.com/search/users?q=trung%40example.com+in%3Aemail"))


class BackportBaseBranchFilterTests(unittest.TestCase):
    def test_is_excluded_base_branch_classification(self):
        self.assertFalse(is_excluded_base_branch("main"))
        self.assertFalse(is_excluded_base_branch("MAIN"))
        self.assertFalse(is_excluded_base_branch(None))
        self.assertFalse(is_excluded_base_branch(""))
        for branch in (
            "stable/1.113.x",
            "stable/1.112.x",
            "rc/v1.114",
            "release/1.113",
            "releases/1.113",
            "backport/55601",
            "hotfix/urgent",
            "dev",
        ):
            self.assertTrue(is_excluded_base_branch(branch), f"expected excluded: {branch}")
        self.assertFalse(is_excluded_base_branch("master", default_branch="master"))
        self.assertTrue(is_excluded_base_branch("stable/1.0", default_branch="master"))

    def test_weekly_search_adds_base_main_and_skips_backport_items(self):
        since = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
        until = datetime(2026, 12, 18, 23, 59, tzinfo=timezone.utc)
        seen_urls: list[str] = []

        def fake_github(url, token, **_kwargs):
            seen_urls.append(url)
            return {
                "total_count": 4,
                "items": [
                    {
                        "number": 58193,
                        "title": "backport #55601",
                        "user": {"login": "contrib-a", "type": "User", "id": 101},
                        "author_association": "CONTRIBUTOR",
                        "base": {"ref": "stable/1.113.x"},
                        "pull_request": {"merged_at": "2026-12-18T10:00:00Z"},
                    },
                    {
                        "number": 58212,
                        "title": "backport #55601 to 1.112",
                        "user": {"login": "contrib-b", "type": "User", "id": 102},
                        "author_association": "CONTRIBUTOR",
                        "baseRefName": "rc/1.112",
                        "pull_request": {"merged_at": "2026-12-18T11:00:00Z"},
                    },
                    {
                        "number": 58564,
                        "title": "fix: real main PR",
                        "user": {"login": "contrib-c", "type": "User", "id": 103},
                        "author_association": "CONTRIBUTOR",
                        "baseRefName": "main",
                        "pull_request": {"merged_at": "2026-12-18T12:00:00Z"},
                    },
                    {
                        "number": 58565,
                        "title": "fix: search item without base field",
                        "user": {"login": "contrib-d", "type": "User", "id": 104},
                        "author_association": "CONTRIBUTOR",
                        "pull_request": {"merged_at": "2026-12-18T13:00:00Z"},
                    },
                ],
            }

        with mock.patch("aria.engagement.weekly.github_get_json", side_effect=fake_github):
            rows, rate_limited = _search_merged_pages("BerriAI/litellm", since, "tok", until=until)

        self.assertFalse(rate_limited)
        self.assertTrue(seen_urls)
        self.assertIn("base%3Amain", seen_urls[0])
        self.assertEqual([r["number"] for r in rows], [58564, 58565])

    def test_community_groups_skips_backport_base_rows(self):
        groups = community_groups(
            [
                _search_row(number=58193, login="backport-dev", user_id=201, base_ref="stable/1.113.x"),
                _search_row(number=58212, login="rc-dev", user_id=202, baseRefName="rc/1.112"),
                _search_row(number=58564, login="main-dev", user_id=203, base_ref="main"),
            ],
            (),
            {},
            org="BerriAI",
        )
        self.assertEqual([g["login"] for g in groups], ["main-dev"])

    def test_expand_rows_graphql_drops_backport_pr_and_its_coauthors(self):
        def fake_graphql(_token, query, _variables):
            self.assertIn("baseRefName", query)
            return {
                "data": {
                    "repository": {
                        "p0": {
                            "number": 58193,
                            "title": "backport #55601",
                            "body": "",
                            "baseRefName": "stable/1.113.x",
                            "mergeCommit": {
                                "message": (
                                    "fix: backport (#58193)\n\n"
                                    "Co-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n"
                                ),
                                "authors": {"nodes": []},
                                "committer": None,
                            },
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        },
                        "p1": {
                            "number": 58564,
                            "title": "fix: real work",
                            "body": "",
                            "baseRefName": "main",
                            "mergeCommit": {
                                "message": (
                                    "fix: real work (#58564)\n\n"
                                    "Co-authored-by: Real Contrib <70001+realcontrib@users.noreply.github.com>\n"
                                ),
                                "authors": {"nodes": []},
                                "committer": None,
                            },
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        },
                    }
                }
            }

        rows = expand_rows_with_coauthors(
            [
                _search_row(number=58193, login="kerry-berri", user_id=10, association="MEMBER"),
                _search_row(number=58564, login="devin-ai-integration[bot]", user_id=20, type="Bot", association="NONE"),
            ],
            "BerriAI/litellm",
            "tok",
            graphql_caller=fake_graphql,
            org="BerriAI",
        )
        self.assertEqual([r["number"] for r in rows], [58564, 58564])
        self.assertEqual(
            [(r["login"], r.get("is_coauthor", False)) for r in rows],
            [("devin-ai-integration[bot]", False), ("realcontrib", True)],
        )

    def test_fetch_pr_coauthors_rest_skips_backport_branch(self):
        calls: list[str] = []

        def getter(url, _token, **_kwargs):
            calls.append(url)
            if url.endswith("/pulls/58193"):
                return {
                    "number": 58193,
                    "title": "backport",
                    "body": "Co-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n",
                    "base": {"ref": "stable/1.113.x"},
                    "merge_commit_sha": "b" * 40,
                }
            raise AssertionError(f"should not fetch commits for backport PR: {url}")

        self.assertEqual(fetch_pr_coauthors("BerriAI/litellm", 58193, "tok", getter=getter), [])
        self.assertEqual(len(calls), 1)

    def test_roles_sync_ingest_and_backfill_exclude_backport_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = get_config(minimal_roles_env(tmpdir))
            store = Store(config.roles_db_path)
            self.addCleanup(store.close)

            # 1) REST ingest skips stable/* and rc/* PRs (even for community authors).
            for num, branch in ((58193, "stable/1.113.x"), (58212, "rc/1.112")):
                info, excluded = _ingest_community_pull(
                    config,
                    store,
                    num,
                    org="BerriAI",
                    org_members=frozenset(),
                    pull_fetcher=lambda _r, n, _t, b=branch: {
                        "number": n,
                        "merged": True,
                        "merged_at": "2026-12-18T12:00:00Z",
                        "title": f"backport #{n}",
                        "base": {"ref": b},
                        "author_association": "CONTRIBUTOR",
                        "user": {"login": "outside-dev", "id": 5001, "type": "User"},
                        "body": "Co-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n",
                    },
                    files_fetcher=lambda *_a: [],
                )
                self.assertTrue(excluded)
                self.assertIsNone(info)
                self.assertIsNone(store.get_pull(config.github_repository, num))

            # 2) GraphQL backfill queries base:main and skips nodes targeting stable/*.
            seen_queries: list[str] = []

            def fake_graphql(_token, query, variables):
                if "BackfillMergedPulls" in query:
                    seen_queries.append(variables["q"])
                    self.assertIn("baseRefName", query)
                    return {
                        "data": {
                            "rateLimit": {"remaining": 4900, "resetAt": "2026-12-19T00:00:00Z", "cost": 1},
                            "search": {
                                "issueCount": 2,
                                "pageInfo": {"hasNextPage": False, "endCursor": None},
                                "nodes": [
                                    {
                                        "number": 58193,
                                        "title": "backport",
                                        "mergedAt": "2026-12-18T10:00:00Z",
                                        "authorAssociation": "CONTRIBUTOR",
                                        "baseRefName": "stable/1.113.x",
                                        "author": {"__typename": "User", "login": "outside-dev", "databaseId": 5001},
                                        "labels": {"nodes": []},
                                        "body": "",
                                        "mergeCommit": {"message": "", "authors": {"nodes": []}},
                                        "commits": {"nodes": []},
                                    },
                                    {
                                        "number": 58564,
                                        "title": "main pr",
                                        "mergedAt": "2026-12-18T11:00:00Z",
                                        "authorAssociation": "CONTRIBUTOR",
                                        "baseRefName": "main",
                                        "author": {"__typename": "User", "login": "outside-dev", "databaseId": 5001},
                                        "labels": {"nodes": []},
                                        "body": "",
                                        "mergeCommit": {"message": "", "authors": {"nodes": []}},
                                        "commits": {"nodes": []},
                                    },
                                ],
                            },
                        }
                    }
                return {"data": {"repository": {"p0": {"files": {"pageInfo": {"hasNextPage": False}, "nodes": []}}}}}

            start = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
            end = datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc)
            done, stored, _scanned, rl, to = _scan_backfill_window_graphql(
                config,
                store,
                start,
                end,
                org="BerriAI",
                org_members=frozenset(),
                graphql_caller=fake_graphql,
                files_fetcher=lambda *_a: [],
            )
            self.assertTrue(done)
            self.assertFalse(rl)
            self.assertFalse(to)
            self.assertEqual(stored, 1)
            self.assertTrue(seen_queries)
            self.assertIn("base:main", seen_queries[0])
            self.assertIsNone(store.get_pull(config.github_repository, 58193))
            self.assertIsNotNone(store.get_pull(config.github_repository, 58564))

    def test_api_merged_searches_include_base_main(self):
        start = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
        end = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
        with mock.patch("aria.core.api._pace_github_search"), \
                mock.patch("aria.core.api._request_json", return_value={"total_count": 0, "incomplete_results": False, "items": []}) as req:
            core_api.fetch_merged_numbers("BerriAI/litellm", start, end, "tok")
            core_api.fetch_author_merged_count("BerriAI/litellm", "octocat", "tok")
        self.assertIn("base%3Amain", req.call_args_list[0].args[0].full_url)
        self.assertIn("base%3Amain", req.call_args_list[1].args[0].full_url)


class CherryPickCoAuthorExclusionTests(unittest.TestCase):
    CHERRY_PICK_MSG = (
        "fix(proxy): backport fix (#55601)\n\n"
        "Co-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n\n"
        "(cherry picked from commit cf1ebf8a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e)\n"
    )

    def test_cherry_pick_detection_and_parser_skip(self):
        for msg in (
            self.CHERRY_PICK_MSG,
            "fix\n\nCo-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n(cherry picked from commit cf1ebf8…)",
            "fix\n\nCo-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n(CHERRY PICKED FROM COMMIT CF1EBF8)",
            "fix\n\nCo-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n(cherry-picked from commit cf1ebf8)",
        ):
            self.assertTrue(is_cherry_pick_message(msg))
            self.assertEqual(parse_co_authored_by(msg), [])

    def test_cherry_pick_commit_ignored_in_graphql_path(self):
        def fake_graphql(_token, _query, _variables):
            return {
                "data": {
                    "repository": {
                        "p0": {
                            "number": 58193,
                            "title": "backport fix",
                            "body": self.CHERRY_PICK_MSG,
                            "baseRefName": "main",
                            "mergeCommit": {
                                "message": self.CHERRY_PICK_MSG,
                                "authors": {"nodes": []},
                                "committer": None,
                            },
                            "commits": {
                                "pageInfo": {"hasNextPage": False},
                                "nodes": [
                                    {
                                        "commit": {
                                            "message": self.CHERRY_PICK_MSG,
                                            "authors": {"nodes": []},
                                            "committer": None,
                                        }
                                    }
                                ],
                            },
                        },
                        "p1": {
                            # Even when squash message drops the cherry-pick note, the PR commit's
                            # cherry-pick provenance prevents re-crediting Rick while keeping a fresh co-author.
                            "number": 58194,
                            "title": "mixed PR",
                            "body": "",
                            "baseRefName": "main",
                            "mergeCommit": {
                                "message": (
                                    "mixed PR (#58194)\n\n"
                                    "Co-authored-by: Rick <26716961+Bytechoreographer@users.noreply.github.com>\n"
                                    "Co-authored-by: Fresh Dev <80001+freshdev@users.noreply.github.com>\n"
                                ),
                                "authors": {"nodes": []},
                                "committer": None,
                            },
                            "commits": {
                                "pageInfo": {"hasNextPage": False},
                                "nodes": [
                                    {
                                        "commit": {
                                            "message": self.CHERRY_PICK_MSG,
                                            "authors": {"nodes": []},
                                            "committer": None,
                                        }
                                    },
                                    {
                                        "commit": {
                                            "message": (
                                                "feat: new work\n\n"
                                                "Co-authored-by: Fresh Dev <80001+freshdev@users.noreply.github.com>\n"
                                            ),
                                            "authors": {"nodes": []},
                                            "committer": None,
                                        }
                                    },
                                ],
                            },
                        },
                    }
                }
            }

        rows = expand_rows_with_coauthors(
            [
                _search_row(number=58193, login="kerry-berri", user_id=10, association="MEMBER"),
                _search_row(number=58194, login="kerry-berri", user_id=10, association="MEMBER"),
            ],
            "BerriAI/litellm",
            "tok",
            graphql_caller=fake_graphql,
            org="BerriAI",
        )
        coauthor_pairs = [(r["login"], r["number"]) for r in rows if r.get("is_coauthor")]
        self.assertEqual(coauthor_pairs, [("freshdev", 58194)])

    def test_cherry_pick_commit_ignored_in_rest_path(self):
        merge_sha = "c" * 40

        def getter(url, _token, **_kwargs):
            if url.endswith("/pulls/58193"):
                return {
                    "number": 58193,
                    "title": "backport fix",
                    "body": "",
                    "base": {"ref": "main"},
                    "merge_commit_sha": merge_sha,
                }
            if url.endswith(f"/commits/{merge_sha}"):
                return {"commit": {"message": self.CHERRY_PICK_MSG}}
            if "/pulls/58193/commits" in url:
                return [{"commit": {"message": self.CHERRY_PICK_MSG}}]
            return {}

        self.assertEqual(fetch_pr_coauthors("BerriAI/litellm", 58193, "tok", getter=getter), [])

        # Mixed REST PR: cherry-picked commit + fresh commit credits only fresh co-author.
        def mixed_getter(url, _token, **_kwargs):
            if url.endswith("/pulls/58195"):
                return {
                    "number": 58195,
                    "title": "mixed",
                    "body": "",
                    "base": {"ref": "main"},
                    "merge_commit_sha": None,
                }
            if "/pulls/58195/commits" in url:
                return [
                    {"commit": {"message": self.CHERRY_PICK_MSG}},
                    {
                        "commit": {
                            "message": (
                                "feat: follow-up\n\n"
                                "Co-authored-by: Fresh Dev <80001+freshdev@users.noreply.github.com>\n"
                            )
                        }
                    },
                ]
            return {}

        people = fetch_pr_coauthors("BerriAI/litellm", 58195, "tok", getter=mixed_getter)
        self.assertEqual([p["login"] for p in people], ["freshdev"])

    def test_roles_sync_graphql_coauthors_skips_cherry_pick(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = get_config(minimal_roles_env(tmpdir))
            node = {
                "number": 58193,
                "title": "backport",
                "baseRefName": "main",
                "body": "",
                "mergeCommit": {"message": self.CHERRY_PICK_MSG, "authors": {"nodes": []}},
                "commits": {"nodes": [{"commit": {"message": self.CHERRY_PICK_MSG, "author": None}}]},
            }
            self.assertEqual(
                _extract_graphql_pr_coauthors(
                    node,
                    primary_login="kerry-berri",
                    config=config,
                    org="BerriAI",
                    org_members=frozenset(),
                ),
                [],
            )


class BulkRetroactiveCoAuthorExclusionTests(unittest.TestCase):
    @staticmethod
    def _bulk_trailers(count: int) -> str:
        lines = [
            "Co-authored-by: sukhdeepj <90001+sukhdeepj@users.noreply.github.com>",
            "Co-authored-by: aakash <90002+aakash@users.noreply.github.com>",
            "Co-authored-by: Bharath <90003+Bharath@users.noreply.github.com>",
        ]
        for idx in range(len(lines), count):
            lines.append(
                f"Co-authored-by: Contributor {idx} <{90001 + idx}+contrib-{idx}@users.noreply.github.com>"
            )
        return "\n".join(lines[:count]) + "\n"

    def test_retroactive_credit_phrasing_detection(self):
        self.assertTrue(
            is_retroactive_credit_message(
                "Add retroactive credit for 29 earlier outside contributors whose prior PRs were re-landed"
            )
        )
        self.assertTrue(is_retroactive_credit_message("Retroactively crediting prior PR authors"))
        self.assertTrue(is_retroactive_credit_message("Co-author backfill for previous PRs"))
        self.assertFalse(is_retroactive_credit_message("fix(proxy): adopt community fix from #58309"))
        self.assertFalse(is_retroactive_credit_message("feat: add provider support"))

    def test_bulk_30_coauthors_like_pr_59340_ignored_in_graphql_and_rest_and_roles(self):
        bulk_30_msg = "chore: wording from #57349\n\n" + self._bulk_trailers(30)
        bulk_10_msg = "chore: merge many authors\n\n" + self._bulk_trailers(MAX_COAUTHORS_PER_PR + 2)
        search_calls: list[str] = []

        # 1) GraphQL path
        def fake_graphql(_token, _query, _variables):
            return {
                "data": {
                    "repository": {
                        "p0": {
                            "number": 59340,
                            "title": "chore: wording from #57349",
                            "body": bulk_30_msg,
                            "baseRefName": "main",
                            "mergeCommit": {"message": bulk_30_msg, "authors": {"nodes": []}, "committer": None},
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        },
                        "p1": {
                            "number": 59341,
                            "title": "chore: 10 coauthors",
                            "body": "",
                            "baseRefName": "main",
                            "mergeCommit": {"message": bulk_10_msg, "authors": {"nodes": []}, "committer": None},
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        },
                    }
                }
            }

        def rest_spy(url, _token, **_kwargs):
            search_calls.append(url)
            return {}

        rows = expand_rows_with_coauthors(
            [
                _search_row(number=59340, login="kenneth-berri", user_id=30, association="MEMBER"),
                _search_row(number=59341, login="kenneth-berri", user_id=30, association="MEMBER"),
            ],
            "BerriAI/litellm",
            "tok",
            getter=rest_spy,
            graphql_caller=fake_graphql,
            org="BerriAI",
        )
        self.assertEqual([r for r in rows if r.get("is_coauthor")], [])
        self.assertEqual(search_calls, [])

        # 2) REST path (both 30-trailer and 10-trailer PRs)
        def rest_getter(url, _token, **_kwargs):
            if url.endswith("/pulls/59340"):
                return {
                    "number": 59340,
                    "title": "chore: wording from #57349",
                    "body": bulk_30_msg,
                    "base": {"ref": "main"},
                    "merge_commit_sha": None,
                }
            if "/pulls/59340/commits" in url:
                return []
            if "/search/users" in url:
                raise AssertionError("bulk co-author list must not trigger /search/users calls")
            return {}

        self.assertEqual(fetch_pr_coauthors("BerriAI/litellm", 59340, "tok", getter=rest_getter), [])

        # 3) roles_sync GraphQL backfill co-author extraction
        with tempfile.TemporaryDirectory() as tmpdir:
            config = get_config(minimal_roles_env(tmpdir))
            node = {
                "number": 59340,
                "title": "chore: wording from #57349",
                "baseRefName": "main",
                "body": bulk_30_msg,
                "mergeCommit": {"message": bulk_30_msg, "authors": {"nodes": []}},
                "commits": {"nodes": []},
            }
            self.assertEqual(
                _extract_graphql_pr_coauthors(
                    node,
                    primary_login="kenneth-berri",
                    config=config,
                    org="BerriAI",
                    org_members=frozenset(),
                ),
                [],
            )

    def test_explicit_retroactive_credit_phrasing_skips_even_small_trailer_list(self):
        retro_body = (
            "Adding retroactive credit for earlier outside contributors whose prior PRs were re-landed.\n\n"
            "Co-authored-by: sukhdeepj <90001+sukhdeepj@users.noreply.github.com>\n"
            "Co-authored-by: aakash <90002+aakash@users.noreply.github.com>\n"
        )

        def rest_getter(url, _token, **_kwargs):
            if url.endswith("/pulls/59342"):
                return {
                    "number": 59342,
                    "title": "chore: update docs",
                    "body": retro_body,
                    "base": {"ref": "main"},
                    "merge_commit_sha": None,
                }
            if "/pulls/59342/commits" in url:
                return []
            return {}

        self.assertEqual(fetch_pr_coauthors("BerriAI/litellm", 59342, "tok", getter=rest_getter), [])

    def test_legitimate_small_group_and_devin_coauthors_still_credit_properly(self):
        devin_msg = (
            "fix(router): absorb community fix (#58564)\n\n"
            "Co-authored-by: Devin AI <158243242+devin-ai-integration[bot]@users.noreply.github.com>\n"
            "Co-authored-by: Claude <noreply@anthropic.com>\n"
            "Co-authored-by: Community Hero <91001+community-hero@users.noreply.github.com>\n"
            "Co-authored-by: Second Dev <91002+second-dev@users.noreply.github.com>\n"
        )
        collab_msg = (
            "feat(provider): 3-person collaboration (#58819)\n\n"
            "Co-authored-by: Alice <91003+alice-oss@users.noreply.github.com>\n"
            "Co-authored-by: Alice <alice@example.com>\n"
            "Co-authored-by: Bob <91004+bob-oss@users.noreply.github.com>\n"
            "Co-authored-by: Carol <91005+carol-oss@users.noreply.github.com>\n"
        )

        def fake_graphql(_token, _query, _variables):
            return {
                "data": {
                    "repository": {
                        "p0": {
                            "number": 58564,
                            "title": "fix(router): absorb community fix",
                            "body": "",
                            "baseRefName": "main",
                            "mergeCommit": {"message": devin_msg, "authors": {"nodes": []}, "committer": None},
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        },
                        "p1": {
                            "number": 58819,
                            "title": "feat(provider): 3-person collaboration",
                            "body": "",
                            "baseRefName": "main",
                            "mergeCommit": {"message": collab_msg, "authors": {"nodes": []}, "committer": None},
                            "commits": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                        },
                    }
                }
            }

        rows = expand_rows_with_coauthors(
            [
                _search_row(
                    number=58564,
                    login="devin-ai-integration[bot]",
                    user_id=158243242,
                    type="Bot",
                    association="NONE",
                ),
                _search_row(
                    number=58819,
                    login="maint-alice",
                    user_id=1,
                    association="MEMBER",
                ),
            ],
            "BerriAI/litellm",
            "tok",
            getter=lambda url, _tok, **_kw: {"items": []} if "/search/users" in url else {},
            graphql_caller=fake_graphql,
            maintainers=("maint-alice",),
            org="BerriAI",
        )
        groups = community_groups(rows, ("maint-alice",), {}, org="BerriAI")
        credited = {g["login"]: [p["number"] for p in g["pulls"]] for g in groups}
        self.assertEqual(
            credited,
            {
                "community-hero": [58564],
                "second-dev": [58564],
                "alice-oss": [58819],
                "bob-oss": [58819],
                "carol-oss": [58819],
            },
        )


if __name__ == "__main__":
    unittest.main()
