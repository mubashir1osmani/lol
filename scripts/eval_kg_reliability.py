#!/usr/bin/env python3
"""Run Aria's Knowledge Graph reliability eval (offline mock mode or local live model mode).

Examples:
  # Offline CI-safe replay (zero API keys, zero network):
  python3 scripts/eval_kg_reliability.py --mode mock

  # Offline mock replay against a freshly built full LiteLLM KG:
  python3 scripts/eval_kg_reliability.py --mode mock --kg-db .data/litellm_kg.db

  # Local live evaluation with a real model (requires ANTHROPIC_API_KEY / OPENAI_API_KEY):
  python3 scripts/eval_kg_reliability.py --mode live --model anthropic/claude-sonnet-4-5 --kg-db .data/litellm_kg.db
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.kg_eval import run_live_comparison, run_mock_comparison  # noqa: E402


def _print_table(report: dict) -> None:
    label = "MOCK-BASED EVAL (mocked LLM)" if report.get("mock_eval") else "LIVE MODEL EVAL"
    print(f"\n=== Aria Knowledge Graph Reliability Eval [{label}] ===")
    print(f"Metric formula: {report['metric']['formula']}")
    wo = report["without_kg"]["summary"]
    wi = report["with_kg"]["summary"]
    delta = report["delta"]
    print(f"PRs evaluated: {wi['total_prs']} ({wi['defective_prs']} defective, {wi['clean_prs']} clean merged)\n")
    print(f"{'Metric':24s} {'Without KG':>12s} {'With KG':>12s} {'Delta':>10s}")
    print("-" * 62)
    for key in ("outcome_agreement", "finding_recall", "placement_accuracy", "false_positive_rate", "reliability_score"):
        print(f"{key:24s} {wo[key]:12.4f} {wi[key]:12.4f} {delta[key]:+10.4f}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Aria KG PR review reliability evaluation.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--kg-db", default=None, help="Path to SQLite KG database (optional in mock mode).")
    parser.add_argument("--model", default=None, help="Model name for --mode live.")
    parser.add_argument("--pr", type=int, action="append", help="Specific PR number(s) to evaluate.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report instead of summary table.")
    args = parser.parse_args(argv)

    if args.mode == "mock":
        report = run_mock_comparison(kg_db_path=args.kg_db, pr_filter=args.pr)
    else:
        report = run_live_comparison(
            kg_db_path=args.kg_db or ".data/litellm_kg.db",
            model=args.model,
            pr_filter=args.pr,
        )
        if report.get("skipped"):
            print(json.dumps(report, indent=2))
            return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
