#!/usr/bin/env python3
"""Build or inspect the LiteLLM codebase knowledge graph SQLite artifact.

Examples:
  python3 scripts/build_litellm_kg.py --output .data/litellm_kg.db
  python3 scripts/build_litellm_kg.py --from-dir /path/to/litellm --output .data/litellm_kg.db
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aria.pr_review.kg_builder import (  # noqa: E402
    DEFAULT_KG_BRANCH,
    DEFAULT_KG_DB_PATH,
    build_graph_from_dir,
    build_graph_from_github,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the LiteLLM codebase knowledge graph SQLite database.")
    parser.add_argument("--output", default=DEFAULT_KG_DB_PATH, help="Destination SQLite DB path.")
    parser.add_argument("--repository", default="BerriAI/litellm", help="GitHub owner/repo.")
    parser.add_argument("--branch", default=DEFAULT_KG_BRANCH, help="Git branch to index.")
    parser.add_argument("--from-dir", default=None, help="Build from a local checkout instead of GitHub tarball.")
    parser.add_argument("--commit-sha", default=None, help="Optional commit SHA override.")
    args = parser.parse_args(argv)

    if args.from_dir:
        stats = build_graph_from_dir(
            args.from_dir,
            args.output,
            commit_sha=args.commit_sha or "local",
            repository=args.repository,
            branch=args.branch,
        )
    else:
        stats = build_graph_from_github(
            args.output,
            repository=args.repository,
            branch=args.branch,
            commit_sha=args.commit_sha,
        )
    print(json.dumps(stats.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
