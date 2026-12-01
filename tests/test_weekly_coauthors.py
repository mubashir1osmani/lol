import tempfile
import unittest
from unittest import mock

from aria.core.config import get_config
from aria.core.store import Store
from aria.engagement.coauthors import (
    expand_rows_with_coauthors,
    fetch_pr_coauthors,
    login_from_noreply_email,
    parse_co_authored_by,
)
from aria.engagement.roles_sync import _ingest_community_pull
from aria.engagement.weekly import community_groups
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


if __name__ == "__main__":
    unittest.main()
