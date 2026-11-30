"""Low-memory streaming downloader and packager for the LiteLLM Knowledge Graph artifact.

Downloads the prebuilt gzipped SQLite knowledge graph and its JSON manifest from
a public GitHub Release asset so memory-constrained Render instances never run
the AST graph build in-process by default.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from aria.pr_review.kg_builder import KG_SCHEMA_VERSION, read_kg_meta

DEFAULT_KG_BUILD_MODE = "download"
VALID_KG_BUILD_MODES = ("download", "local")
DEFAULT_KG_RELEASE_REPO = "mubashir1osmani/lol"
DEFAULT_KG_RELEASE_TAG = "litellm-kg-latest"
DEFAULT_KG_ARTIFACT_ASSET = "litellm_kg.db.gz"
DEFAULT_KG_MANIFEST_ASSET = "litellm_kg_manifest.json"
DEFAULT_KG_MANIFEST_URL = (
    f"https://github.com/{DEFAULT_KG_RELEASE_REPO}/releases/download/"
    f"{DEFAULT_KG_RELEASE_TAG}/{DEFAULT_KG_MANIFEST_ASSET}"
)
DEFAULT_KG_ARTIFACT_URL = (
    f"https://github.com/{DEFAULT_KG_RELEASE_REPO}/releases/download/"
    f"{DEFAULT_KG_RELEASE_TAG}/{DEFAULT_KG_ARTIFACT_ASSET}"
)

_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_KG_COMPRESSED_BYTES = 100 * 1024 * 1024
_MAX_KG_DB_BYTES = 256 * 1024 * 1024
_MANIFEST_TIMEOUT_SECONDS = 20.0
_DOWNLOAD_TIMEOUT_SECONDS = 120.0
_USER_AGENT = "aria-litellm-kg-downloader"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_SECRET_RE = re.compile(
    r"(?i)(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|Bearer\s+[A-Za-z0-9._\-]{8,})"
)


@dataclass(frozen=True)
class KGManifest:
    commit_sha: str
    built_at: str
    size: int | None
    sha256: str
    schema_version: str = KG_SCHEMA_VERSION
    repository: str = "BerriAI/litellm"
    branch: str = "main"
    gzip_size: int | None = None
    gzip_sha256: str | None = None
    asset_name: str = DEFAULT_KG_ARTIFACT_ASSET


@dataclass(frozen=True)
class KGDownloadResult:
    status: str  # "completed", "skipped", or "failed"
    commit_sha: str
    size_bytes: int
    duration_seconds: float
    compressed_bytes: int = 0
    reason: str = ""


class _HashingStreamReader:
    """Streaming file-like wrapper that bounds compressed bytes and hashes on the fly."""

    def __init__(self, raw, *, max_bytes: int) -> None:
        self._raw = raw
        self._max_bytes = max_bytes
        self.hasher = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read(size)
        if chunk:
            self.bytes_read += len(chunk)
            if self.bytes_read > self._max_bytes:
                raise ValueError(f"compressed artifact exceeds max size limit ({self._max_bytes} bytes)")
            self.hasher.update(chunk)
        return chunk


def _safe_log_text(text: object, limit: int = 200) -> str:
    cleaned = _SECRET_RE.sub("[redacted]", str(text or ""))
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned).strip()
    if len(cleaned) > limit:
        return cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def _safe_url_for_log(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme and parts.netloc:
        return _safe_log_text(f"{parts.scheme}://{parts.netloc}{parts.path}", 200)
    return _safe_log_text(url, 200)


def _validate_https_url(url: str, name: str) -> str:
    cleaned = (url or "").strip()
    parts = urlsplit(cleaned)
    if parts.scheme != "https" or not parts.hostname or not parts.netloc or parts.username or parts.password:
        raise ValueError(f"{name} must be an https URL without embedded credentials")
    return cleaned


def _parse_optional_positive_int(raw: object, field_name: str, *, maximum: int) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"manifest {field_name} must be a positive integer")
    if raw <= 0 or raw > maximum:
        raise ValueError(f"manifest {field_name} out of bounds: {raw}")
    return raw


def parse_kg_manifest(raw: bytes | str | dict) -> KGManifest:
    """Parse and validate a KG release manifest JSON payload."""
    if isinstance(raw, bytes):
        parsed = json.loads(raw.decode("utf-8"))
    elif isinstance(raw, str):
        parsed = json.loads(raw)
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ValueError("manifest must be a JSON object")

    if not isinstance(parsed, dict):
        raise ValueError("manifest must be a JSON object")

    commit_sha = str(parsed.get("commit_sha", "") or "").strip().lower()
    if not _COMMIT_SHA_RE.fullmatch(commit_sha):
        raise ValueError("manifest commit_sha is missing or invalid")

    sha256 = str(parsed.get("sha256", "") or "").strip().lower()
    if not _SHA256_RE.fullmatch(sha256):
        raise ValueError("manifest sha256 is missing or invalid")

    built_at = str(parsed.get("built_at", "") or "").strip()
    size = _parse_optional_positive_int(parsed.get("size"), "size", maximum=_MAX_KG_DB_BYTES)
    gzip_size = _parse_optional_positive_int(parsed.get("gzip_size"), "gzip_size", maximum=_MAX_KG_COMPRESSED_BYTES)

    raw_gzip_sha = parsed.get("gzip_sha256")
    gzip_sha256: str | None = None
    if raw_gzip_sha is not None and str(raw_gzip_sha).strip():
        candidate = str(raw_gzip_sha).strip().lower()
        if not _SHA256_RE.fullmatch(candidate):
            raise ValueError("manifest gzip_sha256 is invalid")
        gzip_sha256 = candidate

    schema_version = str(parsed.get("schema_version") or KG_SCHEMA_VERSION).strip()
    repository = str(parsed.get("repository") or "BerriAI/litellm").strip()
    branch = str(parsed.get("branch") or "main").strip()
    asset_name = str(parsed.get("asset_name") or DEFAULT_KG_ARTIFACT_ASSET).strip()

    return KGManifest(
        commit_sha=commit_sha,
        built_at=built_at,
        size=size,
        sha256=sha256,
        schema_version=schema_version,
        repository=repository,
        branch=branch,
        gzip_size=gzip_size,
        gzip_sha256=gzip_sha256,
        asset_name=asset_name,
    )


def _read_bounded(resp, max_bytes: int) -> bytes:
    buf = bytearray()
    while True:
        remaining = (max_bytes + 1) - len(buf)
        if remaining <= 0:
            break
        chunk = resp.read(min(_DOWNLOAD_CHUNK_BYTES, remaining))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) > max_bytes:
        raise ValueError(f"manifest exceeds max size ({max_bytes} bytes)")
    return bytes(buf)


def fetch_kg_manifest(
    manifest_url: str = DEFAULT_KG_MANIFEST_URL,
    *,
    timeout: float = _MANIFEST_TIMEOUT_SECONDS,
    opener=urlopen,
) -> KGManifest:
    """Fetch and parse the public KG release manifest without authentication."""
    url = _validate_https_url(manifest_url, "KG_MANIFEST_URL")
    req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with opener(req, timeout=timeout) as resp:
        data = _read_bounded(resp, _MAX_MANIFEST_BYTES)
    return parse_kg_manifest(data)


def _sanity_check_sqlite_db(db_path: Path, *, expected_commit_sha: str) -> dict[str, str]:
    """Open the downloaded SQLite database read-only and verify integrity and metadata."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        check_rows = conn.execute("PRAGMA quick_check(1)").fetchall()
        if not check_rows or str(check_rows[0][0]).lower() != "ok":
            raise ValueError("sqlite quick_check failed")
        rows = conn.execute("SELECT key, value FROM meta").fetchall()
        meta = {str(k): str(v) for k, v in rows}
        if meta.get("schema_version") != KG_SCHEMA_VERSION:
            raise ValueError(
                f"sqlite schema_version mismatch: got {meta.get('schema_version')!r}, expected {KG_SCHEMA_VERSION!r}"
            )
        db_sha = meta.get("commit_sha", "").strip().lower()
        if db_sha != expected_commit_sha:
            raise ValueError(
                f"sqlite commit_sha mismatch: got {db_sha[:12]!r}, expected {expected_commit_sha[:12]!r}"
            )
        conn.execute("SELECT COUNT(*) FROM modules").fetchone()
        conn.execute("SELECT COUNT(*) FROM conventions").fetchone()
        return meta
    finally:
        conn.close()


def package_kg_artifact(
    db_path: str | Path,
    gzip_path: str | Path,
    manifest_path: str | Path,
    *,
    asset_name: str | None = None,
) -> dict:
    """Compress a built KG SQLite DB to ``gzip_path`` and write its manifest JSON to ``manifest_path``."""
    src = Path(db_path)
    if not src.is_file():
        raise FileNotFoundError(f"KG database not found: {src}")
    meta = read_kg_meta(src)
    if not meta:
        raise ValueError(f"KG database is missing meta table: {src}")
    commit_sha = meta.get("commit_sha", "").strip().lower()
    if not _COMMIT_SHA_RE.fullmatch(commit_sha):
        raise ValueError(f"KG database has invalid commit_sha: {commit_sha!r}")

    gz_target = Path(gzip_path)
    gz_target.parent.mkdir(parents=True, exist_ok=True)
    db_hasher = hashlib.sha256()
    db_size = 0

    fd_gz, tmp_gz_name = tempfile.mkstemp(prefix=".litellm_kg_gz_", suffix=".tmp", dir=str(gz_target.parent))
    tmp_gz_path = Path(tmp_gz_name)
    try:
        with os.fdopen(fd_gz, "wb") as raw_gz_file:
            with gzip.GzipFile(
                filename=src.name,
                mode="wb",
                fileobj=raw_gz_file,
                compresslevel=6,
                mtime=0,
            ) as gz_out:
                with src.open("rb") as db_in:
                    while True:
                        chunk = db_in.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        db_size += len(chunk)
                        db_hasher.update(chunk)
                        gz_out.write(chunk)
        os.replace(tmp_gz_path, gz_target)
    except Exception:
        tmp_gz_path.unlink(missing_ok=True)
        raise

    gz_hasher = hashlib.sha256()
    gz_size = 0
    with gz_target.open("rb") as gz_in:
        while True:
            chunk = gz_in.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            gz_size += len(chunk)
            gz_hasher.update(chunk)

    manifest = {
        "schema_version": meta.get("schema_version", KG_SCHEMA_VERSION),
        "repository": meta.get("repository", "BerriAI/litellm"),
        "branch": meta.get("branch", "main"),
        "commit_sha": commit_sha,
        "built_at": meta.get("built_at", ""),
        "size": db_size,
        "sha256": db_hasher.hexdigest(),
        "gzip_size": gz_size,
        "gzip_sha256": gz_hasher.hexdigest(),
        "asset_name": asset_name or gz_target.name,
    }

    manifest_target = Path(manifest_path)
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    fd_m, tmp_m_name = tempfile.mkstemp(prefix=".litellm_kg_manifest_", suffix=".tmp", dir=str(manifest_target.parent))
    tmp_m_path = Path(tmp_m_name)
    try:
        with os.fdopen(fd_m, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
            mf.write("\n")
        os.replace(tmp_m_path, manifest_target)
    except Exception:
        tmp_m_path.unlink(missing_ok=True)
        raise

    return manifest


def download_knowledge_graph(
    db_path: str | Path,
    *,
    manifest_url: str = DEFAULT_KG_MANIFEST_URL,
    artifact_url: str = DEFAULT_KG_ARTIFACT_URL,
    force: bool = False,
    manifest_timeout: float = _MANIFEST_TIMEOUT_SECONDS,
    download_timeout: float = _DOWNLOAD_TIMEOUT_SECONDS,
    opener=urlopen,
) -> KGDownloadResult:
    """Fetch the KG manifest and, if newer, stream-download, gunzip, verify, and atomically swap the DB.

    Never raises on network, verification, or SQLite errors; failures keep any
    existing local database untouched and return ``KGDownloadResult(status="failed", ...)``.
    """
    target = Path(db_path)
    started = time.monotonic()
    commit_sha = ""
    tmp_path: Path | None = None

    try:
        manifest = fetch_kg_manifest(manifest_url, timeout=manifest_timeout, opener=opener)
        commit_sha = manifest.commit_sha

        if manifest.schema_version != KG_SCHEMA_VERSION:
            raise ValueError(
                f"schema version mismatch: manifest={manifest.schema_version!r}, expected={KG_SCHEMA_VERSION!r}"
            )

        existing = read_kg_meta(target)
        if (
            not force
            and existing is not None
            and existing.get("schema_version") == KG_SCHEMA_VERSION
            and existing.get("commit_sha", "").strip().lower() == manifest.commit_sha
        ):
            existing_size = target.stat().st_size if target.is_file() else 0
            duration = max(0.0, time.monotonic() - started)
            logging.info(
                "LiteLLM KG download skipped (up to date, sha=%s, path=%s)",
                manifest.commit_sha[:12],
                target,
            )
            return KGDownloadResult(
                status="skipped",
                commit_sha=manifest.commit_sha,
                size_bytes=existing_size,
                duration_seconds=duration,
                reason="up to date",
            )

        validated_artifact_url = _validate_https_url(artifact_url, "KG_ARTIFACT_URL")
        logging.info(
            "LiteLLM KG download started (sha=%s, url=%s, path=%s)",
            manifest.commit_sha[:12],
            _safe_url_for_log(validated_artifact_url),
            target,
        )

        target.parent.mkdir(parents=True, exist_ok=True)
        # Keep the temp file in the destination directory so os.replace is atomic on the same filesystem.
        fd, tmp_name = tempfile.mkstemp(prefix=".litellm_kg_dl_", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)

        db_hasher = hashlib.sha256()
        uncompressed_bytes = 0
        compressed_bytes = 0
        compressed_sha256 = ""

        req = Request(validated_artifact_url, headers={"User-Agent": _USER_AGENT})
        with os.fdopen(fd, "wb") as out_file:
            with opener(req, timeout=download_timeout) as resp:
                counting_reader = _HashingStreamReader(resp, max_bytes=_MAX_KG_COMPRESSED_BYTES)
                with gzip.GzipFile(fileobj=counting_reader, mode="rb") as gz:
                    while True:
                        chunk = gz.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        uncompressed_bytes += len(chunk)
                        if uncompressed_bytes > _MAX_KG_DB_BYTES:
                            raise ValueError(
                                f"decompressed KG exceeds max size limit ({_MAX_KG_DB_BYTES} bytes)"
                            )
                        db_hasher.update(chunk)
                        out_file.write(chunk)
                compressed_bytes = counting_reader.bytes_read
                compressed_sha256 = counting_reader.hasher.hexdigest()
            out_file.flush()
            os.fsync(out_file.fileno())

        actual_sha256 = db_hasher.hexdigest()
        if actual_sha256 != manifest.sha256:
            raise ValueError(
                f"sha256 mismatch: expected {manifest.sha256[:16]}, got {actual_sha256[:16]}"
            )
        if manifest.size is not None and uncompressed_bytes != manifest.size:
            raise ValueError(
                f"size mismatch: expected {manifest.size} bytes, got {uncompressed_bytes} bytes"
            )
        if manifest.gzip_sha256 is not None and compressed_sha256 != manifest.gzip_sha256:
            raise ValueError(
                f"gzip_sha256 mismatch: expected {manifest.gzip_sha256[:16]}, got {compressed_sha256[:16]}"
            )
        if manifest.gzip_size is not None and compressed_bytes != manifest.gzip_size:
            raise ValueError(
                f"gzip_size mismatch: expected {manifest.gzip_size} bytes, got {compressed_bytes} bytes"
            )

        _sanity_check_sqlite_db(tmp_path, expected_commit_sha=manifest.commit_sha)
        os.replace(tmp_path, target)
        tmp_path = None

        duration = max(0.0, time.monotonic() - started)
        logging.info(
            "LiteLLM KG download completed (sha=%s, size=%d bytes, compressed=%d bytes, duration=%.2fs, path=%s)",
            manifest.commit_sha[:12],
            uncompressed_bytes,
            compressed_bytes,
            duration,
            target,
        )
        return KGDownloadResult(
            status="completed",
            commit_sha=manifest.commit_sha,
            size_bytes=uncompressed_bytes,
            compressed_bytes=compressed_bytes,
            duration_seconds=duration,
        )
    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        gzip.BadGzipFile,
        zlib.error,
        EOFError,
        json.JSONDecodeError,
        sqlite3.Error,
        ValueError,
        RuntimeError,
    ) as error:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        reason = _safe_log_text(error)
        duration = max(0.0, time.monotonic() - started)
        logging.warning("LiteLLM KG download failed (reason=%s)", reason)
        return KGDownloadResult(
            status="failed",
            commit_sha=commit_sha,
            size_bytes=0,
            duration_seconds=duration,
            reason=reason,
        )
