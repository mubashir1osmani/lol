"""Read-only retrieval layer over the LiteLLM SQLite Knowledge Graph.

Provides three bounded, sanitized query functions wired into Aria's PR review agent:
- ``kg_lookup_path(db_path, path)``: area, purpose, symbols, neighbors, tests, docs, conventions.
- ``kg_where_should(db_path, feature)``: expected locations, live canonical examples, tests, docs, anti-patterns.
- ``kg_impact(db_path, changed_files)``: direct/transitive dependents, affected/missing tests, placement checks.

All functions fail closed into a safe no-op payload (``{"available": False, ...}``)
when the knowledge graph is disabled, missing, or unreadable.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path

from aria.pr_review.kg_builder import (
    DEFAULT_KG_DB_PATH,
    KG_SCHEMA_VERSION,
    classify_path,
    normalize_repo_path,
)
from aria.pr_review.reviews import discord_safe

_SECRET_RE = re.compile(
    r"(?i)(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|Bearer\s+[A-Za-z0-9._\-]{8,})"
)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_HIGH_FAN_IN_THRESHOLD = 25
_SHARED_CORE_AREAS = frozenset({
    "core_sdk",
    "core_utils",
    "base_llm",
    "http_client",
    "caching",
    "router",
    "proxy_auth",
    "proxy_utils",
})
_ENDPOINT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "batches": ("batch", "batches"),
    "audio_transcription": ("transcription", "transcribe", "whisper", "audio_transcription", "speech"),
    "chat": ("chat", "completion", "completions", "messages"),
    "embeddings": ("embedding", "embeddings", "embed"),
    "responses": ("responses", "response_api", "responses api"),
    "rerank": ("rerank", "reranking"),
    "image_generation": ("image", "images", "image_generation", "dall"),
    "videos": ("video", "videos"),
    "ocr": ("ocr",),
    "files": ("files", "file upload"),
    "realtime": ("realtime", "websocket"),
    "search": ("search", "websearch"),
}


def _safe_str(text: object, limit: int = 240) -> str:
    cleaned = discord_safe(_SECRET_RE.sub("[redacted]", str(text or "")))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > limit:
        return cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def _unavailable(reason: str) -> dict:
    return {
        "available": False,
        "reason": _safe_str(reason, 200),
    }


def _open_readonly(db_path: str | Path) -> tuple[sqlite3.Connection | None, dict[str, str] | None, str | None]:
    path = Path(db_path)
    if not path.is_file():
        return None, None, "knowledge graph is not built yet"
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as error:
        logging.warning("Could not open KG database %s: %s", path, error)
        return None, None, "knowledge graph database is unreadable"
    try:
        rows = conn.execute("SELECT key, value FROM meta").fetchall()
        meta = {str(r["key"]): str(r["value"]) for r in rows}
    except sqlite3.Error:
        conn.close()
        return None, None, "knowledge graph metadata is missing"
    if meta.get("schema_version") != KG_SCHEMA_VERSION:
        conn.close()
        return None, None, "knowledge graph schema version mismatch"
    return conn, meta, None


def _expected_unit_test_path(rel_path: str) -> str | None:
    if not rel_path.startswith("litellm/") or not rel_path.endswith(".py"):
        return None
    rel = rel_path[len("litellm/") :]
    if "/" in rel:
        stem_dir, fname = rel.rsplit("/", 1)
    else:
        stem_dir, fname = "", rel
    stem = fname[:-3]
    if stem == "__init__":
        return f"tests/unit/{stem_dir}/" if stem_dir else "tests/unit/"
    return f"tests/unit/{stem_dir}/test_{stem}.py" if stem_dir else f"tests/unit/test_{stem}.py"


def _is_test_exempt_production_path(rel_path: str) -> bool:
    if not rel_path.startswith("litellm/") or not rel_path.endswith(".py"):
        return True
    name = rel_path.rsplit("/", 1)[-1]
    if name in {"__init__.py", "constants.py", "_version.py"}:
        return True
    if rel_path.startswith(("litellm/types/", "litellm/scripts/")):
        return True
    return False


def _load_conventions_for_area(conn: sqlite3.Connection, area: str, *, limit: int = 2) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, area, title, summary, expected_paths_json, test_paths_json, doc_paths_json, anti_patterns_json
        FROM conventions
        WHERE area = ?
        LIMIT ?
        """,
        (area, limit),
    ).fetchall()
    out: list[dict] = []
    for row in rows:
        out.append({
            "id": str(row["id"]),
            "title": _safe_str(row["title"], 100),
            "summary": _safe_str(row["summary"], 360),
            "expected_paths": json.loads(row["expected_paths_json"]),
            "test_paths": json.loads(row["test_paths_json"]),
            "doc_paths": json.loads(row["doc_paths_json"]),
            "anti_patterns": json.loads(row["anti_patterns_json"]),
        })
    return out


def _sibling_providers_for_endpoint(
    conn: sqlite3.Connection,
    endpoint: str,
    *,
    exclude_provider: str | None = None,
    limit: int = 3,
) -> list[dict]:
    preferred = ("openai", "anthropic", "xai", "mistral", "gemini", "vertex_ai", "cohere", "bedrock", "azure")
    rows = conn.execute(
        """
        SELECT provider, dir_path, GROUP_CONCAT(path, '|') AS paths
        FROM modules
        WHERE area = 'provider' AND endpoint = ? AND is_test = 0 AND provider IS NOT NULL
        GROUP BY provider, dir_path
        """,
        (endpoint,),
    ).fetchall()
    candidates: list[tuple[int, str, str, list[str]]] = []
    for row in rows:
        prov = str(row["provider"])
        if exclude_provider and prov == exclude_provider:
            continue
        paths = sorted(p for p in str(row["paths"] or "").split("|") if p)
        has_trans = any(p.endswith("/transformation.py") for p in paths)
        rank = preferred.index(prov) if prov in preferred else (50 if has_trans else 100)
        candidates.append((rank, prov, str(row["dir_path"]), paths))
    candidates.sort(key=lambda item: (item[0], item[1]))
    results: list[dict] = []
    seen_providers: set[str] = set()
    for _rank, prov, dpath, paths in candidates:
        if prov in seen_providers:
            continue
        seen_providers.add(prov)
        results.append({
            "provider": prov,
            "dir": dpath,
            "files": [p.rsplit("/", 1)[-1] for p in paths[:10]],
        })
        if len(results) >= limit:
            break
    return results


def kg_status(db_path: str | Path = DEFAULT_KG_DB_PATH) -> dict:
    """Return compact availability and version metadata for the knowledge graph."""
    conn, meta, err = _open_readonly(db_path)
    if conn is None or meta is None:
        return _unavailable(err or "unavailable")
    try:
        stats = json.loads(meta.get("stats_json", "{}"))
    except json.JSONDecodeError:
        stats = {}
    finally:
        conn.close()
    return {
        "available": True,
        "repository": meta.get("repository", "BerriAI/litellm"),
        "branch": meta.get("branch", "main"),
        "commit_sha": meta.get("commit_sha", ""),
        "built_at": meta.get("built_at", ""),
        "stats": stats,
    }


def kg_lookup_path(db_path: str | Path, path: str) -> dict:
    """Inspect a file's area, purpose, symbols, neighbors, tests, docs, and conventions."""
    norm = normalize_repo_path(path)
    if not norm:
        raise ValueError("path must be a repo-relative file")

    conn, meta, err = _open_readonly(db_path)
    if conn is None or meta is None:
        return _unavailable(err or "unavailable")

    try:
        commit_sha = meta.get("commit_sha", "")
        mod = conn.execute(
            """
            SELECT id, path, module_name, area, dir_path, provider, endpoint, is_test, is_enterprise, loc, docstring, flags_json
            FROM modules
            WHERE path = ?
            """,
            (norm,),
        ).fetchone()

        if mod is not None:
            mod_id = int(mod["id"])
            area = str(mod["area"])
            dir_path = str(mod["dir_path"])
            provider = mod["provider"]
            endpoint = mod["endpoint"]
            is_test = bool(mod["is_test"])
            is_enterprise = bool(mod["is_enterprise"])
            dir_row = conn.execute("SELECT purpose, file_count, py_count FROM directories WHERE dir_path = ?", (dir_path,)).fetchone()
            purpose = str(dir_row["purpose"]) if dir_row is not None else str(classify_path(norm)["purpose"])

            sym_rows = conn.execute(
                """
                SELECT name, kind, bases, decorators, lineno, is_async
                FROM symbols
                WHERE module_id = ?
                ORDER BY CASE kind WHEN 'class' THEN 0 ELSE 1 END, lineno
                LIMIT 20
                """,
                (mod_id,),
            ).fetchall()
            symbols = [
                {
                    "name": _safe_str(r["name"], 80),
                    "kind": str(r["kind"]),
                    "bases": [b for b in str(r["bases"] or "").split(",") if b],
                    "decorators": [d for d in str(r["decorators"] or "").split(",") if d],
                    "line": int(r["lineno"]),
                }
                for r in sym_rows
            ]

            same_dir = [
                str(r["path"])
                for r in conn.execute(
                    "SELECT path FROM modules WHERE dir_path = ? AND path != ? ORDER BY path LIMIT 12",
                    (dir_path, norm),
                ).fetchall()
            ]
            imports = [
                str(r["path"])
                for r in conn.execute(
                    """
                    SELECT m.path
                    FROM module_edges e
                    JOIN modules m ON m.id = e.dst_module_id
                    WHERE e.src_module_id = ?
                    ORDER BY m.path
                    LIMIT 15
                    """,
                    (mod_id,),
                ).fetchall()
            ]
            imported_by_total = int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM module_edges e
                    JOIN modules m ON m.id = e.src_module_id
                    WHERE e.dst_module_id = ? AND m.is_test = 0
                    """,
                    (mod_id,),
                ).fetchone()[0]
            )
            imported_by = [
                str(r["path"])
                for r in conn.execute(
                    """
                    SELECT m.path
                    FROM module_edges e
                    JOIN modules m ON m.id = e.src_module_id
                    WHERE e.dst_module_id = ? AND m.is_test = 0
                    ORDER BY m.path
                    LIMIT 15
                    """,
                    (mod_id,),
                ).fetchall()
            ]
            test_rows = conn.execute(
                """
                SELECT test_path, match_type
                FROM test_mappings
                WHERE module_path = ?
                ORDER BY CASE match_type WHEN 'mirror_path' THEN 0 ELSE 1 END, test_path
                LIMIT 15
                """,
                (norm,),
            ).fetchall()
            tests = [{"path": str(r["test_path"]), "match": str(r["match_type"])} for r in test_rows]
            try:
                flags = json.loads(mod["flags_json"] or "{}")
            except json.JSONDecodeError:
                flags = {}
            payload: dict = {
                "available": True,
                "graph_version": commit_sha[:12],
                "path": norm,
                "exists_in_main": True,
                "module_name": mod["module_name"],
                "area": area,
                "purpose": _safe_str(purpose, 200),
                "dir_path": dir_path,
                "provider": provider,
                "endpoint": endpoint,
                "is_test": is_test,
                "is_enterprise": is_enterprise,
                "loc": int(mod["loc"]),
                "docstring": _safe_str(mod["docstring"], 180),
                "flags": flags,
                "symbols": symbols,
                "neighbors": {
                    "same_dir": same_dir,
                    "imports": imports,
                    "imported_by": imported_by,
                    "imported_by_total": imported_by_total,
                },
                "tests": tests,
                "expected_unit_test_path": _expected_unit_test_path(norm),
            }
        else:
            info = classify_path(norm)
            area = str(info["area"])
            dir_path = norm.rsplit("/", 1)[0] if "/" in norm else "."
            provider = info.get("provider")
            endpoint = info.get("endpoint")
            is_test = bool(info["is_test"])
            is_enterprise = bool(info["is_enterprise"])

            # Walk upward to find the nearest existing directory in the graph.
            nearest_dir = None
            cur_dir = dir_path
            while cur_dir and cur_dir != ".":
                drow = conn.execute(
                    "SELECT dir_path, area, purpose, file_count, py_count FROM directories WHERE dir_path = ?",
                    (cur_dir,),
                ).fetchone()
                if drow is not None:
                    nearest_dir = {
                        "dir_path": str(drow["dir_path"]),
                        "area": str(drow["area"]),
                        "purpose": _safe_str(drow["purpose"], 180),
                        "py_count": int(drow["py_count"]),
                    }
                    break
                cur_dir = cur_dir.rsplit("/", 1)[0] if "/" in cur_dir else ""

            same_dir = [
                str(r["path"])
                for r in conn.execute(
                    "SELECT path FROM modules WHERE dir_path = ? ORDER BY path LIMIT 12",
                    (dir_path,),
                ).fetchall()
            ]
            # Check for existing tests in the mirrored test directory.
            expected_test = _expected_unit_test_path(norm)
            tests = []
            if expected_test:
                test_dir = expected_test.rsplit("/", 1)[0] if "/" in expected_test else "tests/unit"
                for r in conn.execute(
                    "SELECT path FROM modules WHERE is_test = 1 AND dir_path = ? ORDER BY path LIMIT 8",
                    (test_dir,),
                ).fetchall():
                    tests.append({"path": str(r["path"]), "match": "sibling_test_dir"})

            payload = {
                "available": True,
                "graph_version": commit_sha[:12],
                "path": norm,
                "exists_in_main": False,
                "area": area,
                "purpose": _safe_str(info["purpose"], 200),
                "dir_path": dir_path,
                "nearest_existing_dir": nearest_dir,
                "provider": provider,
                "endpoint": endpoint,
                "is_test": is_test,
                "is_enterprise": is_enterprise,
                "neighbors": {
                    "same_dir": same_dir,
                },
                "tests": tests,
                "expected_unit_test_path": expected_test,
            }

        # Provider context & sibling layouts when inspecting a provider path.
        if provider:
            prov_row = conn.execute(
                "SELECT provider_name, kind, endpoints_json, has_transformation, has_handler, has_common_utils, test_paths_json FROM providers WHERE provider_name = ?",
                (provider,),
            ).fetchone()
            if prov_row is not None:
                payload["provider_info"] = {
                    "kind": str(prov_row["kind"]),
                    "endpoints": json.loads(prov_row["endpoints_json"]),
                    "has_transformation": bool(prov_row["has_transformation"]),
                    "has_handler": bool(prov_row["has_handler"]),
                    "has_common_utils": bool(prov_row["has_common_utils"]),
                    "existing_tests": json.loads(prov_row["test_paths_json"])[:8],
                }
            if endpoint:
                payload["sibling_providers"] = _sibling_providers_for_endpoint(
                    conn,
                    str(endpoint),
                    exclude_provider=str(provider),
                    limit=3,
                )

        # Related docs (if indexed in the snapshot).
        docs_list: list[dict] = []
        if provider:
            for r in conn.execute(
                "SELECT path, title FROM docs WHERE provider = ? ORDER BY path LIMIT 5",
                (provider,),
            ).fetchall():
                docs_list.append({"path": str(r["path"]), "title": _safe_str(r["title"], 100)})
        if not docs_list and area != "docs":
            for r in conn.execute(
                "SELECT path, title FROM docs WHERE topic LIKE ? ORDER BY path LIMIT 4",
                (f"%{area.replace('_', '%')}%",),
            ).fetchall():
                docs_list.append({"path": str(r["path"]), "title": _safe_str(r["title"], 100)})
        if docs_list:
            payload["docs"] = docs_list

        # Conventions & placement guidance.
        conventions = _load_conventions_for_area(conn, area, limit=2)
        if not conventions and area in {"proxy_passthrough", "proxy_spend", "proxy_utils"}:
            conventions = _load_conventions_for_area(conn, "proxy", limit=1)
        payload["conventions"] = conventions

        notes: list[str] = []
        if norm == "litellm/proxy/proxy_server.py":
            notes.append("High-fan-in core proxy module; new routes belong in dedicated litellm/proxy/*_endpoints/ modules.")
        if norm in {"litellm/main.py", "litellm/utils.py", "litellm/__init__.py"}:
            notes.append("Core SDK hub; avoid provider-specific branches or one-off provider top-level functions here.")
        if area == "provider" and endpoint and not norm.endswith(("transformation.py", "handler.py", "common_utils.py", "__init__.py")):
            siblings = payload.get("sibling_providers") or []
            if any("transformation.py" in (s.get("files") or ()) for s in siblings):
                notes.append(
                    f"Sibling providers for '{endpoint}' follow transformation.py (+ optional handler.py); verify this file matches sibling layout."
                )
        if is_enterprise:
            notes.append("Enterprise module; keep enterprise features isolated from OSS core imports.")
        if payload.get("neighbors", {}).get("imported_by_total", 0) >= _HIGH_FAN_IN_THRESHOLD:
            notes.append(
                f"Shared hub imported by {payload['neighbors']['imported_by_total']} production modules; trace callers and regressions carefully."
            )
        if notes:
            payload["placement_notes"] = notes

        return payload
    finally:
        conn.close()


def _detect_endpoint_from_query(query_lower: str) -> str | None:
    for endpoint, keywords in _ENDPOINT_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            return endpoint
    return None


def _live_examples_for_convention(conn: sqlite3.Connection, conv_id: str, query_lower: str) -> list[str]:
    if conv_id == "openai_like_provider":
        rows = conn.execute(
            "SELECT provider_name FROM providers WHERE kind = 'openai_like' ORDER BY provider_name LIMIT 6"
        ).fetchall()
        sample = [str(r["provider_name"]) for r in rows]
        examples = ["litellm/llms/openai_like/providers.json", "litellm/llms/openai_like/dynamic_config.py"]
        if sample:
            examples.append("registered openai_like examples: " + ", ".join(sample))
        return examples

    if conv_id == "standalone_provider":
        endpoint = _detect_endpoint_from_query(query_lower) or "chat"
        siblings = _sibling_providers_for_endpoint(conn, endpoint, limit=3)
        examples = [f"{s['dir']}/ ({', '.join(s['files'][:4])})" for s in siblings]
        base_rows = conn.execute(
            "SELECT path FROM modules WHERE area = 'base_llm' AND endpoint = ? AND is_test = 0 ORDER BY path LIMIT 2",
            (endpoint,),
        ).fetchall()
        examples.extend(str(r["path"]) for r in base_rows)
        return examples[:6]

    if conv_id == "proxy_route":
        rows = conn.execute(
            "SELECT dir_path FROM directories WHERE dir_path LIKE 'litellm/proxy/%_endpoints' ORDER BY py_count DESC LIMIT 6"
        ).fetchall()
        return [str(r["dir_path"]) for r in rows]

    if conv_id == "proxy_auth":
        rows = conn.execute(
            "SELECT path FROM modules WHERE area = 'proxy_auth' AND is_test = 0 ORDER BY loc DESC LIMIT 6"
        ).fetchall()
        return [str(r["path"]) for r in rows]

    if conv_id == "proxy_guardrails" or conv_id == "guardrail_hook":
        rows = conn.execute(
            "SELECT dir_path FROM directories WHERE dir_path LIKE 'litellm/proxy/guardrails/guardrail_hooks/%' ORDER BY py_count DESC LIMIT 6"
        ).fetchall()
        return [str(r["dir_path"]) for r in rows]

    if conv_id == "router_component":
        rows = conn.execute(
            "SELECT path FROM modules WHERE area = 'router' AND is_test = 0 ORDER BY loc DESC LIMIT 6"
        ).fetchall()
        return [str(r["path"]) for r in rows]

    if conv_id == "caching_component":
        rows = conn.execute(
            "SELECT path FROM modules WHERE area = 'caching' AND is_test = 0 ORDER BY loc DESC LIMIT 6"
        ).fetchall()
        return [str(r["path"]) for r in rows]

    if conv_id == "logging_integration_callback":
        rows = conn.execute(
            """
            SELECT m.path
            FROM modules m
            WHERE m.area = 'integrations' AND m.is_test = 0
              AND m.flags_json LIKE '%has_custom_logger%'
            ORDER BY m.path
            LIMIT 6
            """
        ).fetchall()
        if not rows:
            rows = conn.execute(
                "SELECT dir_path AS path FROM directories WHERE dir_path LIKE 'litellm/integrations/%' ORDER BY py_count DESC LIMIT 6"
            ).fetchall()
        return [str(r["path"]) for r in rows]

    if conv_id == "enterprise_vs_oss":
        rows = conn.execute(
            "SELECT dir_path FROM directories WHERE area = 'enterprise' AND py_count > 0 ORDER BY py_count DESC LIMIT 6"
        ).fetchall()
        return [str(r["dir_path"]) for r in rows]

    if conv_id == "model_pricing_catalog":
        rows = conn.execute(
            "SELECT path FROM modules WHERE area = 'model_catalog' ORDER BY path LIMIT 4"
        ).fetchall()
        return [str(r["path"]) for r in rows]

    if conv_id == "tests_and_docs_layout":
        rows = conn.execute(
            "SELECT dir_path FROM directories WHERE dir_path LIKE 'tests/unit/%' ORDER BY py_count DESC LIMIT 6"
        ).fetchall()
        return [str(r["dir_path"]) for r in rows]

    return []


def kg_where_should(db_path: str | Path, feature: str) -> dict:
    """Return expected locations, live canonical examples, tests, docs, and anti-patterns for ``feature``."""
    raw_query = (feature or "").strip()
    if not raw_query:
        raise ValueError("feature description is required")
    query_safe = _safe_str(raw_query, 240)
    query_lower = query_safe.lower()
    tokens = set(_TOKEN_RE.findall(query_lower))

    conn, meta, err = _open_readonly(db_path)
    if conn is None or meta is None:
        return _unavailable(err or "unavailable")

    try:
        commit_sha = meta.get("commit_sha", "")
        rows = conn.execute(
            """
            SELECT id, area, title, summary, expected_paths_json, test_paths_json, doc_paths_json, anti_patterns_json, keywords_json
            FROM conventions
            """
        ).fetchall()

        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            keywords = [str(k).lower() for k in json.loads(row["keywords_json"])]
            score = 0.0
            for kw in keywords:
                if kw in query_lower:
                    score += 3.0 if " " in kw else 2.0
                else:
                    kw_toks = set(_TOKEN_RE.findall(kw))
                    overlap = len(tokens & kw_toks)
                    if overlap:
                        score += overlap * 0.9
            title_toks = set(_TOKEN_RE.findall(str(row["title"]).lower()))
            score += len(tokens & title_toks) * 0.6
            if row["id"] == "openai_like_provider" and ("openai-compatible" in query_lower or "openai compatible" in query_lower or "openai_like" in query_lower):
                score += 5.0
            if row["id"] == "standalone_provider" and any(k in query_lower for k in ("non-openai", "standalone", "custom provider", "transformation", "batch", "transcription", "audio", "rerank", "ocr")):
                score += 3.0
            if score > 0:
                scored.append((score, row))

        scored.sort(key=lambda item: (-item[0], str(item[1]["id"])))
        top_rows = [row for _score, row in scored[:3]]
        if not top_rows:
            # Fallback: search directories/modules matching tokens.
            dir_hits: list[dict] = []
            for tok in sorted(t for t in tokens if len(t) >= 3)[:4]:
                for r in conn.execute(
                    "SELECT dir_path, area, purpose, py_count FROM directories WHERE dir_path LIKE ? ORDER BY py_count DESC LIMIT 3",
                    (f"%{tok}%",),
                ).fetchall():
                    dir_hits.append({
                        "dir_path": str(r["dir_path"]),
                        "area": str(r["area"]),
                        "purpose": _safe_str(r["purpose"], 160),
                    })
            return {
                "available": True,
                "graph_version": commit_sha[:12],
                "feature": query_safe,
                "matches": [],
                "matching_directories": dir_hits[:8],
            }

        matches: list[dict] = []
        for row in top_rows:
            conv_id = str(row["id"])
            matches.append({
                "id": conv_id,
                "area": str(row["area"]),
                "title": _safe_str(row["title"], 100),
                "summary": _safe_str(row["summary"], 380),
                "expected_paths": json.loads(row["expected_paths_json"]),
                "canonical_examples": _live_examples_for_convention(conn, conv_id, query_lower),
                "test_paths": json.loads(row["test_paths_json"]),
                "doc_paths": json.loads(row["doc_paths_json"]),
                "anti_patterns": json.loads(row["anti_patterns_json"]),
            })

        return {
            "available": True,
            "graph_version": commit_sha[:12],
            "feature": query_safe,
            "matches": matches,
        }
    finally:
        conn.close()


def _normalize_file_list(changed_files: object) -> list[str]:
    raw_items: list[str] = []
    if isinstance(changed_files, str):
        raw_items = [part.strip() for part in changed_files.split(",") if part.strip()]
    elif isinstance(changed_files, (list, tuple, set)):
        raw_items = [str(item).strip() for item in changed_files if str(item).strip()]
    else:
        raise ValueError("changed_files must be a list of repo-relative paths")
    ordered: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        norm = normalize_repo_path(item)
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
        if len(ordered) >= 40:
            break
    return ordered


def kg_impact(db_path: str | Path, changed_files: list[str] | tuple[str, ...] | str) -> dict:
    """Analyze downstream dependents, affected/missing tests, and placement checks for ``changed_files``."""
    paths = _normalize_file_list(changed_files)
    if not paths:
        raise ValueError("changed_files must include at least one repo-relative path")

    conn, meta, err = _open_readonly(db_path)
    if conn is None or meta is None:
        return _unavailable(err or "unavailable")

    try:
        commit_sha = meta.get("commit_sha", "")
        changed_set = set(paths)
        changed_tests = [p for p in paths if classify_path(p)["is_test"]]
        changed_test_set = set(changed_tests)

        areas_touched: list[str] = []
        changed_summary: list[dict] = []
        changed_mod_ids: list[int] = []
        core_hubs_affected: list[dict] = []
        affected_tests_ordered: list[str] = []
        affected_tests_seen: set[str] = set()
        missing_tests: list[dict] = []
        placement_checks: list[dict] = []
        seen_checks: set[tuple[str, str]] = set()
        related_docs_seen: set[str] = set()
        related_docs: list[dict] = []

        def _add_check(kind: str, severity_hint: str, path: str, message: str, expected: list[str] | None = None) -> None:
            key = (kind, path)
            if key in seen_checks:
                return
            seen_checks.add(key)
            item: dict = {
                "kind": kind,
                "severity_hint": severity_hint,
                "path": path,
                "message": _safe_str(message, 280),
            }
            if expected:
                item["expected"] = expected[:5]
            placement_checks.append(item)

        touched_providers_endpoints: dict[tuple[str, str], list[str]] = {}
        touched_enterprise_prod = False
        touched_oss_prod = False

        for p in paths:
            mod = conn.execute(
                """
                SELECT id, area, provider, endpoint, is_test, is_enterprise, fan_in, flags_json
                FROM modules
                WHERE path = ?
                """,
                (p,),
            ).fetchone()
            info = classify_path(p)
            exists_in_main = mod is not None
            area = str(mod["area"]) if mod is not None else str(info["area"])
            provider = mod["provider"] if mod is not None else info.get("provider")
            endpoint = mod["endpoint"] if mod is not None else info.get("endpoint")
            is_test = bool(mod["is_test"]) if mod is not None else bool(info["is_test"])
            is_enterprise = bool(mod["is_enterprise"]) if mod is not None else bool(info["is_enterprise"])
            try:
                flags = json.loads(mod["flags_json"] or "{}") if mod is not None else {}
            except json.JSONDecodeError:
                flags = {}

            if area not in areas_touched:
                areas_touched.append(area)
            if not is_test and p.endswith(".py"):
                if is_enterprise:
                    touched_enterprise_prod = True
                elif p.startswith("litellm/"):
                    touched_oss_prod = True
            if area == "provider" and provider and endpoint and not is_test:
                touched_providers_endpoints.setdefault((str(provider), str(endpoint)), []).append(p)

            fan_in = 0
            mapped_tests: list[str] = []
            if mod is not None:
                mod_id = int(mod["id"])
                changed_mod_ids.append(mod_id)
                fan_in = int(mod["fan_in"] or 0)
                for trow in conn.execute(
                    """
                    SELECT test_path FROM test_mappings
                    WHERE module_path = ?
                    ORDER BY CASE match_type WHEN 'mirror_path' THEN 0 ELSE 1 END, test_path
                    LIMIT 12
                    """,
                    (p,),
                ).fetchall():
                    tp = str(trow["test_path"])
                    mapped_tests.append(tp)
                    if tp not in affected_tests_seen:
                        affected_tests_seen.add(tp)
                        affected_tests_ordered.append(tp)

                if not is_test and (fan_in >= _HIGH_FAN_IN_THRESHOLD or p in {
                    "litellm/main.py",
                    "litellm/utils.py",
                    "litellm/__init__.py",
                    "litellm/router.py",
                    "litellm/proxy/proxy_server.py",
                    "litellm/litellm_core_utils/litellm_logging.py",
                    "litellm/llms/custom_httpx/http_handler.py",
                }):
                    core_hubs_affected.append({"path": p, "fan_in": fan_in, "area": area})

            # Check if a matching test was touched in the PR.
            expected_test = _expected_unit_test_path(p)
            has_matching_test = bool(
                (set(mapped_tests) & changed_test_set)
                or (expected_test and expected_test in changed_test_set)
                or (
                    provider
                    and any(
                        t.startswith((f"tests/unit/llms/{provider}/", f"tests/test_litellm/llms/{provider}/"))
                        for t in changed_tests
                    )
                )
                or (
                    p.startswith("litellm/")
                    and "/" in p[len("litellm/") :]
                    and any(
                        t.startswith((
                            f"tests/unit/{p[len('litellm/'):].rsplit('/', 1)[0]}/",
                            f"tests/test_litellm/{p[len('litellm/'):].rsplit('/', 1)[0]}/",
                        ))
                        for t in changed_tests
                    )
                )
            )

            if not _is_test_exempt_production_path(p) and not has_matching_test:
                missing_tests.append({
                    "path": p,
                    "expected_unit_test": expected_test,
                    "existing_mapped_tests": mapped_tests[:4],
                })

            changed_summary.append({
                "path": p,
                "exists_in_main": exists_in_main,
                "area": area,
                "fan_in": fan_in,
                "mapped_tests_count": len(mapped_tests),
                "has_matching_test_in_pr": has_matching_test,
            })

            # Per-file architectural checks grounded in KG.
            if p == "litellm/proxy/proxy_server.py" and not any(
                other.startswith("litellm/proxy/") and other.endswith("_endpoints.py") or "_endpoints/" in other
                for other in paths
                if other != p
            ):
                _add_check(
                    "proxy_server_placement",
                    "suggestion",
                    p,
                    f"Modifies high-fan-in litellm/proxy/proxy_server.py ({fan_in} importers); new proxy routes belong in dedicated litellm/proxy/*_endpoints/ modules.",
                    ["litellm/proxy/<domain>_endpoints/"],
                )

            if not is_test and not area.startswith("proxy") and not is_enterprise and flags.get("imports_llm_router"):
                _add_check(
                    "sdk_without_proxy",
                    "info",
                    p,
                    "Non-proxy module imports llm_router in main; if this PR touches router usage, verify standalone SDK callers still work when llm_router is None.",
                )

            if not is_test and not is_enterprise and flags.get("imports_enterprise"):
                _add_check(
                    "enterprise_oss_boundary",
                    "info",
                    p,
                    "OSS module imports enterprise code in main; verify optional import guard and license boundary isolation are preserved.",
                    ["litellm/enterprise/"],
                )

            if provider:
                for drow in conn.execute(
                    "SELECT path, title FROM docs WHERE provider = ? ORDER BY path LIMIT 3",
                    (provider,),
                ).fetchall():
                    dp = str(drow["path"])
                    if dp not in related_docs_seen:
                        related_docs_seen.add(dp)
                        related_docs.append({"path": dp, "title": _safe_str(drow["title"], 100)})

        # Cross-file placement checks.
        for (provider, endpoint), prov_files in sorted(touched_providers_endpoints.items()):
            prov_row = conn.execute(
                "SELECT kind, has_transformation, has_handler FROM providers WHERE provider_name = ?",
                (provider,),
            ).fetchone()
            siblings = _sibling_providers_for_endpoint(conn, endpoint, exclude_provider=provider, limit=2)
            siblings_use_transformation = any(
                "transformation.py" in (s.get("files") or ()) for s in siblings
            )
            pr_has_transformation = any(f.endswith("/transformation.py") for f in prov_files)
            endpoint_trans_row = conn.execute(
                "SELECT 1 FROM modules WHERE provider = ? AND endpoint = ? AND path LIKE '%/transformation.py' LIMIT 1",
                (provider, endpoint),
            ).fetchone()
            main_has_endpoint_transformation = endpoint_trans_row is not None
            if siblings_use_transformation and not pr_has_transformation and not main_has_endpoint_transformation:
                sibling_examples = [f"{s['dir']}/transformation.py" for s in siblings]
                _add_check(
                    "provider_layout_missing_transformation",
                    "suggestion",
                    prov_files[0],
                    f"Provider '{provider}' ({endpoint}) does not follow sibling transformation.py layout seen in {', '.join(s['provider'] for s in siblings)}.",
                    sibling_examples,
                )
            if prov_row is not None and prov_row["kind"] == "openai_like":
                _add_check(
                    "provider_already_openai_like",
                    "suggestion",
                    prov_files[0],
                    f"Provider '{provider}' is already registered in litellm/llms/openai_like/providers.json; avoid duplicating it as a custom Python package unless non-OpenAI-compatible.",
                    ["litellm/llms/openai_like/providers.json"],
                )

        if "litellm/__init__.py" in changed_set and touched_providers_endpoints:
            providers_names = ", ".join(sorted({p for p, _ in touched_providers_endpoints}))
            _add_check(
                "provider_top_level_init_export",
                "bug",
                "litellm/__init__.py",
                f"Modifies litellm/__init__.py alongside provider code ({providers_names}); do not add provider-specific top-level SDK functions to litellm/__init__.py.",
                ["litellm/llms/<provider>/<endpoint>/transformation.py"],
            )

        if (
            "model_prices_and_context_window.json" in changed_set
            and "litellm/model_prices_and_context_window_backup.json" not in changed_set
        ):
            _add_check(
                "model_pricing_backup_sync",
                "suggestion",
                "model_prices_and_context_window.json",
                "Updates model_prices_and_context_window.json without litellm/model_prices_and_context_window_backup.json; verify backup sync if required.",
                ["litellm/model_prices_and_context_window_backup.json"],
            )

        if touched_enterprise_prod and touched_oss_prod:
            _add_check(
                "enterprise_oss_mixed_pr",
                "suggestion",
                next(p for p in paths if classify_path(p)["is_enterprise"]),
                "PR touches both OSS litellm/ and enterprise modules; verify OSS paths do not hard-depend on enterprise imports.",
                ["litellm/enterprise/"],
            )

        if missing_tests and not changed_tests:
            sample_missing = [m["path"] for m in missing_tests[:3]]
            expected_list = [m["expected_unit_test"] for m in missing_tests[:3] if m.get("expected_unit_test")]
            _add_check(
                "missing_tests",
                "bug",
                sample_missing[0],
                f"Production code changed ({', '.join(sample_missing)}) with no test files updated in the PR.",
                expected_list,
            )

        # Direct (1-hop) and transitive (2-hop) production dependents from the import graph.
        direct_dependents: list[dict] = []
        transitive_dependents: list[str] = []
        direct_ids: list[int] = []
        if changed_mod_ids:
            placeholders = ",".join("?" for _ in changed_mod_ids)
            dir_rows = conn.execute(
                f"""
                SELECT src.id, src.path, src.area, src.fan_in
                FROM module_edges e
                JOIN modules src ON src.id = e.src_module_id
                WHERE e.dst_module_id IN ({placeholders})
                  AND src.is_test = 0
                  AND src.id NOT IN ({placeholders})
                GROUP BY src.id
                ORDER BY src.fan_in DESC, src.path
                LIMIT 20
                """,
                [*changed_mod_ids, *changed_mod_ids],
            ).fetchall()
            for r in dir_rows:
                direct_ids.append(int(r["id"]))
                direct_dependents.append({
                    "path": str(r["path"]),
                    "area": str(r["area"]),
                    "fan_in": int(r["fan_in"]),
                })
                if int(r["fan_in"]) >= _HIGH_FAN_IN_THRESHOLD and not any(
                    h["path"] == str(r["path"]) for h in core_hubs_affected
                ):
                    core_hubs_affected.append({
                        "path": str(r["path"]),
                        "fan_in": int(r["fan_in"]),
                        "area": str(r["area"]),
                    })

            if direct_ids:
                d_ph = ",".join("?" for _ in direct_ids)
                exclude_ids = list(set(changed_mod_ids) | set(direct_ids))
                ex_ph = ",".join("?" for _ in exclude_ids)
                t_rows = conn.execute(
                    f"""
                    SELECT DISTINCT src.path
                    FROM module_edges e
                    JOIN modules src ON src.id = e.src_module_id
                    WHERE e.dst_module_id IN ({d_ph})
                      AND src.is_test = 0
                      AND src.id NOT IN ({ex_ph})
                    ORDER BY src.path
                    LIMIT 15
                    """,
                    [*direct_ids, *exclude_ids],
                ).fetchall()
                transitive_dependents = [str(r["path"]) for r in t_rows]

        max_fan_in = max((item["fan_in"] for item in changed_summary), default=0)
        if core_hubs_affected or max_fan_in >= _HIGH_FAN_IN_THRESHOLD or len(direct_dependents) >= 10:
            blast_radius = "high"
        elif direct_dependents or any(a in _SHARED_CORE_AREAS for a in areas_touched):
            blast_radius = "medium"
        else:
            blast_radius = "low"

        if blast_radius == "high" and direct_dependents:
            top_hub = core_hubs_affected[0]["path"] if core_hubs_affected else changed_summary[0]["path"]
            _add_check(
                "high_blast_radius",
                "info",
                top_hub,
                f"High blast radius: {len(direct_dependents)}+ direct production dependents (max fan-in {max_fan_in}). Trace callers with find_callers before approving.",
                [d["path"] for d in direct_dependents[:4]],
            )

        # Sort changed_summary so highest-impact and missing-test production files appear first.
        changed_summary.sort(
            key=lambda item: (
                0 if not item["has_matching_test_in_pr"] and item["area"] not in {"tests_unit", "tests", "tests_integration"} else 1,
                -int(item["fan_in"]),
                str(item["path"]),
            )
        )
        return {
            "available": True,
            "graph_version": commit_sha[:12],
            "blast_radius": blast_radius,
            "areas_touched": areas_touched[:8],
            "changed_summary": changed_summary[:8],
            "direct_dependents": direct_dependents[:8],
            "transitive_dependents": transitive_dependents[:6],
            "core_hubs_affected": core_hubs_affected[:5],
            "affected_tests": affected_tests_ordered[:8],
            "missing_tests": [
                {
                    "path": m["path"],
                    "expected_unit_test": m["expected_unit_test"],
                    "existing_mapped_tests": (m.get("existing_mapped_tests") or [])[:2],
                }
                for m in missing_tests[:5]
            ],
            "placement_checks": placement_checks[:5],
            "related_docs": related_docs[:4],
        }
    finally:
        conn.close()


def kg_bundle_overview(db_path: str | Path, changed_files: list[str] | tuple[str, ...]) -> dict | None:
    """Compact summary attached to ``review_bundle`` when KG is present; returns None when unavailable."""
    if not changed_files:
        return None
    try:
        impact = kg_impact(db_path, list(changed_files))
    except ValueError:
        return None
    if not impact.get("available"):
        return None
    return {
        "graph_version": impact["graph_version"],
        "blast_radius": impact["blast_radius"],
        "areas_touched": impact["areas_touched"][:5],
        "core_hubs_affected": [h["path"] for h in impact["core_hubs_affected"][:3]],
        "direct_dependents_count": len(impact["direct_dependents"]),
        "missing_tests_count": len(impact["missing_tests"]),
        "placement_checks": [
            {"kind": c["kind"], "path": c["path"], "message": _safe_str(c["message"], 140)}
            for c in impact["placement_checks"][:3]
        ],
    }
