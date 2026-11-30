"""Offline mock-only unit tests for the LiteLLM KG downloader and artifact packager."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError

from aria.core.config import Config, get_config
from aria.pr_review.kg_builder import build_graph_from_dir, refresh_knowledge_graph
from aria.pr_review.kg_downloader import (
    DEFAULT_KG_ARTIFACT_URL,
    DEFAULT_KG_BUILD_MODE,
    DEFAULT_KG_MANIFEST_URL,
    download_knowledge_graph,
    package_kg_artifact,
    parse_kg_manifest,
)
from aria.pr_review.kg_query import kg_lookup_path, kg_status
from scripts import build_litellm_kg
from tests.test_knowledge_graph import _write_mini_repo


class _ChunkedResponse:
    """Fake urllib response returning data in small chunks to exercise streaming."""

    def __init__(self, data: bytes, *, chunk_limit: int = 1024, fail_after_bytes: int | None = None) -> None:
        self._buf = io.BytesIO(data)
        self._chunk_limit = chunk_limit
        self._fail_after_bytes = fail_after_bytes
        self._sent = 0

    def read(self, size: int = -1) -> bytes:
        to_read = self._chunk_limit if size < 0 else min(size, self._chunk_limit)
        if self._fail_after_bytes is not None and self._sent >= self._fail_after_bytes:
            raise TimeoutError("simulated mid-stream read timeout")
        chunk = self._buf.read(to_read)
        self._sent += len(chunk)
        return chunk

    def __enter__(self) -> _ChunkedResponse:
        return self

    def __exit__(self, *_exc) -> None:
        self._buf.close()


class KnowledgeGraphDownloaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.repo_v1 = self.tmp_dir / "repo_v1"
        self.repo_v2 = self.tmp_dir / "repo_v2"
        _write_mini_repo(self.repo_v1)
        _write_mini_repo(self.repo_v2)
        extra_mod = self.repo_v2 / "litellm" / "llms" / "newprov" / "chat" / "transformation.py"
        extra_mod.parent.mkdir(parents=True, exist_ok=True)
        extra_mod.write_text("class NewProvConfig:\n    pass\n", encoding="utf-8")

        self.sha_v1 = "1" * 40
        self.sha_v2 = "2" * 40

        self.src_v1_db = self.tmp_dir / "built_v1.db"
        self.src_v2_db = self.tmp_dir / "built_v2.db"
        build_graph_from_dir(self.repo_v1, self.src_v1_db, commit_sha=self.sha_v1)
        build_graph_from_dir(self.repo_v2, self.src_v2_db, commit_sha=self.sha_v2)

        self.v2_gz = self.tmp_dir / "dist" / "litellm_kg.db.gz"
        self.v2_manifest_path = self.tmp_dir / "dist" / "litellm_kg_manifest.json"
        self.v2_manifest = package_kg_artifact(self.src_v2_db, self.v2_gz, self.v2_manifest_path)

        self.manifest_url = "https://example.test/releases/download/litellm-kg-latest/litellm_kg_manifest.json"
        self.artifact_url = "https://example.test/releases/download/litellm-kg-latest/litellm_kg.db.gz"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_local_v1(self) -> Path:
        data_dir = self.tmp_dir / ".data"
        data_dir.mkdir(parents=True, exist_ok=True)
        local_db = data_dir / "litellm_kg.db"
        local_db.write_bytes(self.src_v1_db.read_bytes())
        return local_db

    def test_manifest_unchanged_skips_download(self) -> None:
        local_db = self._seed_local_v1()
        original_bytes = local_db.read_bytes()
        v1_manifest = {
            "commit_sha": self.sha_v1,
            "built_at": "2026-11-30T04:30:00+00:00",
            "size": len(original_bytes),
            "sha256": hashlib.sha256(original_bytes).hexdigest(),
        }
        requested_urls: list[str] = []

        def fake_opener(req, timeout=0):
            requested_urls.append(req.full_url)
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(json.dumps(v1_manifest).encode("utf-8"))
            raise AssertionError(f"Artifact should not be fetched when manifest is unchanged: {req.full_url}")

        with self.assertLogs(level="INFO") as logs:
            result = download_knowledge_graph(
                local_db,
                manifest_url=self.manifest_url,
                artifact_url=self.artifact_url,
                opener=fake_opener,
            )

        self.assertEqual(result.status, "skipped")
        self.assertEqual(result.commit_sha, self.sha_v1)
        self.assertEqual(requested_urls, [self.manifest_url])
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertTrue(any("skipped" in msg and "up to date" in msg for msg in logs.output))

    def test_manifest_changed_downloads_verifies_and_swaps_atomically(self) -> None:
        local_db = self._seed_local_v1()
        self.assertEqual(kg_status(local_db)["commit_sha"], self.sha_v1)
        self.assertFalse(kg_lookup_path(local_db, "litellm/llms/newprov/chat/transformation.py")["exists_in_main"])

        v2_gz_bytes = self.v2_gz.read_bytes()
        v2_manifest_bytes = self.v2_manifest_path.read_bytes()
        requested_headers: list[dict[str, str]] = []

        def fake_opener(req, timeout=0):
            requested_headers.append(dict(req.header_items()))
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(v2_manifest_bytes, chunk_limit=64)
            if req.full_url == self.artifact_url:
                return _ChunkedResponse(v2_gz_bytes, chunk_limit=1024)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with self.assertLogs(level="INFO") as logs:
            result = download_knowledge_graph(
                local_db,
                manifest_url=self.manifest_url,
                artifact_url=self.artifact_url,
                opener=fake_opener,
            )

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.commit_sha, self.sha_v2)
        self.assertEqual(result.size_bytes, self.v2_manifest["size"])
        self.assertEqual(result.compressed_bytes, len(v2_gz_bytes))
        self.assertEqual(kg_status(local_db)["commit_sha"], self.sha_v2)
        self.assertTrue(kg_lookup_path(local_db, "litellm/llms/newprov/chat/transformation.py")["exists_in_main"])
        # No auth header sent to public release URLs.
        for hdrs in requested_headers:
            self.assertNotIn("Authorization", hdrs)
        # No stray temp files left in .data directory.
        leftovers = [p.name for p in local_db.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        self.assertTrue(any("download started" in msg for msg in logs.output))
        self.assertTrue(any("download completed" in msg and self.sha_v2[:12] in msg and "duration=" in msg for msg in logs.output))

    def test_cold_boot_downloads_when_local_db_missing(self) -> None:
        local_db = self.tmp_dir / ".data" / "missing_kg.db"
        v2_gz_bytes = self.v2_gz.read_bytes()
        v2_manifest_bytes = self.v2_manifest_path.read_bytes()

        def fake_opener(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(v2_manifest_bytes)
            if req.full_url == self.artifact_url:
                return _ChunkedResponse(v2_gz_bytes)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        result = download_knowledge_graph(
            local_db,
            manifest_url=self.manifest_url,
            artifact_url=self.artifact_url,
            opener=fake_opener,
        )
        self.assertEqual(result.status, "completed")
        self.assertTrue(local_db.is_file())
        self.assertEqual(kg_status(local_db)["commit_sha"], self.sha_v2)

    def test_bad_sha256_keeps_old_db_and_cleans_temp(self) -> None:
        local_db = self._seed_local_v1()
        original_bytes = local_db.read_bytes()
        bad_manifest = dict(self.v2_manifest, sha256="0" * 64)
        v2_gz_bytes = self.v2_gz.read_bytes()

        def fake_opener(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(json.dumps(bad_manifest).encode("utf-8"))
            if req.full_url == self.artifact_url:
                return _ChunkedResponse(v2_gz_bytes)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with self.assertLogs(level="INFO") as logs:
            result = download_knowledge_graph(
                local_db,
                manifest_url=self.manifest_url,
                artifact_url=self.artifact_url,
                opener=fake_opener,
            )

        self.assertEqual(result.status, "failed")
        self.assertIn("sha256 mismatch", result.reason)
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertEqual(kg_status(local_db)["commit_sha"], self.sha_v1)
        self.assertEqual([p.name for p in local_db.parent.iterdir() if p.name.endswith(".tmp")], [])
        self.assertTrue(any("download failed" in msg and "sha256 mismatch" in msg for msg in logs.output))

    def test_corrupt_sqlite_and_bad_gzip_keep_old_db(self) -> None:
        local_db = self._seed_local_v1()
        original_bytes = local_db.read_bytes()

        # Case 1: valid gzip + valid sha256 of non-SQLite bytes fails sqlite sanity check.
        bogus_payload = b"definitely not a sqlite database file"
        bogus_gz = gzip.compress(bogus_payload)
        bogus_manifest = {
            "commit_sha": self.sha_v2,
            "built_at": "2026-11-30T04:30:00+00:00",
            "size": len(bogus_payload),
            "sha256": hashlib.sha256(bogus_payload).hexdigest(),
        }

        def fake_opener_bogus(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(json.dumps(bogus_manifest).encode("utf-8"))
            return _ChunkedResponse(bogus_gz)

        with self.assertLogs(level="WARNING") as logs:
            res_bogus = download_knowledge_graph(
                local_db,
                manifest_url=self.manifest_url,
                artifact_url=self.artifact_url,
                opener=fake_opener_bogus,
            )
        self.assertEqual(res_bogus.status, "failed")
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertEqual([p.name for p in local_db.parent.iterdir() if p.name.endswith(".tmp")], [])
        self.assertTrue(any("download failed" in msg for msg in logs.output))

        # Case 2: valid sqlite DB whose internal meta commit_sha disagrees with manifest.
        wrong_sha_db = self.tmp_dir / "wrong_sha.db"
        conn = sqlite3.connect(str(wrong_sha_db))
        try:
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute("CREATE TABLE modules (id INTEGER PRIMARY KEY)")
            conn.execute("CREATE TABLE conventions (id TEXT PRIMARY KEY)")
            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [("schema_version", "1"), ("commit_sha", "9" * 40)],
            )
            conn.commit()
        finally:
            conn.close()
        wrong_bytes = wrong_sha_db.read_bytes()
        wrong_gz = gzip.compress(wrong_bytes)
        wrong_manifest = {
            "commit_sha": self.sha_v2,
            "built_at": "2026-11-30T04:30:00+00:00",
            "size": len(wrong_bytes),
            "sha256": hashlib.sha256(wrong_bytes).hexdigest(),
        }

        def fake_opener_wrong_meta(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(json.dumps(wrong_manifest).encode("utf-8"))
            return _ChunkedResponse(wrong_gz)

        res_wrong = download_knowledge_graph(
            local_db,
            manifest_url=self.manifest_url,
            artifact_url=self.artifact_url,
            opener=fake_opener_wrong_meta,
        )
        self.assertEqual(res_wrong.status, "failed")
        self.assertIn("commit_sha mismatch", res_wrong.reason)
        self.assertEqual(local_db.read_bytes(), original_bytes)

        # Case 3: corrupted gzip stream.
        def fake_opener_bad_gz(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(self.v2_manifest_path.read_bytes())
            return _ChunkedResponse(b"not-a-gzip-stream")

        res_gz = download_knowledge_graph(
            local_db,
            manifest_url=self.manifest_url,
            artifact_url=self.artifact_url,
            opener=fake_opener_bad_gz,
        )
        self.assertEqual(res_gz.status, "failed")
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertEqual([p.name for p in local_db.parent.iterdir() if p.name.endswith(".tmp")], [])

    def test_network_errors_keep_old_db_and_never_crash(self) -> None:
        local_db = self._seed_local_v1()
        original_bytes = local_db.read_bytes()

        # Manifest network error (URLError).
        def fail_manifest(req, timeout=0):
            raise URLError("dns lookup failed")

        with self.assertLogs(level="WARNING") as logs:
            res_net = download_knowledge_graph(
                local_db,
                manifest_url=self.manifest_url,
                artifact_url=self.artifact_url,
                opener=fail_manifest,
            )
        self.assertEqual(res_net.status, "failed")
        self.assertIn("dns lookup failed", res_net.reason)
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertTrue(any("download failed" in msg for msg in logs.output))

        # Artifact HTTP 404 error.
        def fail_artifact_404(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(self.v2_manifest_path.read_bytes())
            raise HTTPError(req.full_url, 404, "Not Found", {}, None)

        res_404 = download_knowledge_graph(
            local_db,
            manifest_url=self.manifest_url,
            artifact_url=self.artifact_url,
            opener=fail_artifact_404,
        )
        self.assertEqual(res_404.status, "failed")
        self.assertIn("404", res_404.reason)
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertEqual([p.name for p in local_db.parent.iterdir() if p.name.endswith(".tmp")], [])

        # Mid-stream timeout during artifact download.
        v2_gz_bytes = self.v2_gz.read_bytes()

        def fail_mid_stream(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(self.v2_manifest_path.read_bytes())
            return _ChunkedResponse(v2_gz_bytes, chunk_limit=512, fail_after_bytes=512)

        res_timeout = download_knowledge_graph(
            local_db,
            manifest_url=self.manifest_url,
            artifact_url=self.artifact_url,
            opener=fail_mid_stream,
        )
        self.assertEqual(res_timeout.status, "failed")
        self.assertIn("timeout", res_timeout.reason)
        self.assertEqual(local_db.read_bytes(), original_bytes)
        self.assertEqual([p.name for p in local_db.parent.iterdir() if p.name.endswith(".tmp")], [])

    def test_refresh_disabled_by_default_never_downloads_or_builds(self) -> None:
        local_db = self.tmp_dir / ".data" / "should_not_exist.db"
        cfg = replace(
            Config("tok", "111", "222"),
            kg_db_path=str(local_db),
            kg_manifest_url=self.manifest_url,
            kg_artifact_url=self.artifact_url,
            litellm_mirror_path=str(self.repo_v2),
        )
        self.assertFalse(cfg.kg_enabled)
        with (
            mock.patch(
                "aria.pr_review.kg_downloader.download_knowledge_graph",
                side_effect=AssertionError("must not download when KG_ENABLED is false"),
            ),
            mock.patch(
                "aria.pr_review.kg_builder.build_graph_from_dir",
                side_effect=AssertionError("must not build locally when KG_ENABLED is false"),
            ),
            mock.patch(
                "aria.pr_review.kg_builder.build_graph_from_github",
                side_effect=AssertionError("must not build from GitHub when KG_ENABLED is false"),
            ),
        ):
            started = refresh_knowledge_graph(cfg, background=False)
        self.assertFalse(started)
        self.assertFalse(local_db.exists())

    def test_refresh_defaults_to_download_mode_and_never_builds_in_process(self) -> None:
        local_db = self._seed_local_v1()
        cfg = replace(
            Config("tok", "111", "222"),
            kg_enabled=True,
            kg_db_path=str(local_db),
            kg_manifest_url=self.manifest_url,
            kg_artifact_url=self.artifact_url,
            # Even with a local mirror configured, default download mode must never build in-process.
            litellm_mirror_path=str(self.repo_v2),
        )
        self.assertEqual(cfg.kg_build_mode, "download")

        v2_gz_bytes = self.v2_gz.read_bytes()
        v2_manifest_bytes = self.v2_manifest_path.read_bytes()

        def fake_opener(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(v2_manifest_bytes)
            return _ChunkedResponse(v2_gz_bytes)

        with (
            mock.patch("aria.pr_review.kg_builder.build_graph_from_dir", side_effect=AssertionError("must not build locally")),
            mock.patch("aria.pr_review.kg_builder.build_graph_from_github", side_effect=AssertionError("must not build locally")),
        ):
            started = refresh_knowledge_graph(cfg, background=False, opener=fake_opener)

        self.assertTrue(started)
        self.assertEqual(kg_status(local_db)["commit_sha"], self.sha_v2)

    def test_refresh_local_mode_keeps_local_builder_available(self) -> None:
        local_db = self.tmp_dir / ".data" / "local_mode.db"
        cfg = replace(
            Config("tok", "111", "222"),
            kg_enabled=True,
            kg_build_mode="local",
            kg_db_path=str(local_db),
            litellm_mirror_path=str(self.repo_v1),
        )
        with mock.patch("aria.pr_review.kg_downloader.download_knowledge_graph", side_effect=AssertionError("should not download in local mode")):
            started = refresh_knowledge_graph(cfg, background=False)
        self.assertTrue(started)
        self.assertTrue(local_db.is_file())
        self.assertTrue(kg_status(local_db)["available"])

    def test_build_script_gzip_and_manifest_roundtrip(self) -> None:
        out_db = self.tmp_dir / "cli_out" / "litellm_kg.db"
        out_gz = self.tmp_dir / "cli_out" / "litellm_kg.db.gz"
        out_manifest = self.tmp_dir / "cli_out" / "litellm_kg_manifest.json"

        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = build_litellm_kg.main([
                "--from-dir",
                str(self.repo_v2),
                "--output",
                str(out_db),
                "--commit-sha",
                self.sha_v2,
                "--gzip-output",
                str(out_gz),
                "--manifest-output",
                str(out_manifest),
            ])
        self.assertEqual(rc, 0)
        self.assertTrue(out_gz.is_file())
        self.assertTrue(out_manifest.is_file())
        manifest = parse_kg_manifest(out_manifest.read_bytes())
        self.assertEqual(manifest.commit_sha, self.sha_v2)
        self.assertEqual(manifest.size, out_db.stat().st_size)

        target_db = self.tmp_dir / "downloaded" / "litellm_kg.db"

        def fake_opener(req, timeout=0):
            if req.full_url == self.manifest_url:
                return _ChunkedResponse(out_manifest.read_bytes())
            return _ChunkedResponse(out_gz.read_bytes())

        res = download_knowledge_graph(
            target_db,
            manifest_url=self.manifest_url,
            artifact_url=self.artifact_url,
            opener=fake_opener,
        )
        self.assertEqual(res.status, "completed")
        self.assertEqual(kg_status(target_db)["commit_sha"], self.sha_v2)

    def test_config_parses_kg_download_settings(self) -> None:
        base_env = {
            "DISCORD_BOT_TOKEN": "tok",
            "OSS_CONTRIBUTIONS_CHANNEL_ID": "111",
            "ANNOUNCEMENTS_CHANNEL_ID": "222",
        }
        default_cfg = get_config(base_env)
        self.assertEqual(default_cfg.kg_build_mode, DEFAULT_KG_BUILD_MODE)
        self.assertEqual(default_cfg.kg_manifest_url, DEFAULT_KG_MANIFEST_URL)
        self.assertEqual(default_cfg.kg_artifact_url, DEFAULT_KG_ARTIFACT_URL)

        custom_cfg = get_config(
            base_env
            | {
                "KG_BUILD_MODE": "local",
                "KG_MANIFEST_URL": "https://cdn.example.com/kg/manifest.json",
                "KG_ARTIFACT_URL": "https://cdn.example.com/kg/litellm_kg.db.gz",
            }
        )
        self.assertEqual(custom_cfg.kg_build_mode, "local")
        self.assertEqual(custom_cfg.kg_manifest_url, "https://cdn.example.com/kg/manifest.json")
        self.assertEqual(custom_cfg.kg_artifact_url, "https://cdn.example.com/kg/litellm_kg.db.gz")

        with self.assertRaises(ValueError):
            get_config(base_env | {"KG_BUILD_MODE": "invalid"})
        with self.assertRaises(ValueError):
            get_config(base_env | {"KG_MANIFEST_URL": "http://example.com/manifest.json"})
        with self.assertRaises(ValueError):
            get_config(base_env | {"KG_ARTIFACT_URL": "file:///tmp/kg.db.gz"})


if __name__ == "__main__":
    unittest.main()
