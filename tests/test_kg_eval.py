"""Offline stdlib-only tests for Aria's Knowledge Graph PR review reliability eval harness."""

from __future__ import annotations

import os
import re
import unittest
from unittest import mock

from evals.kg_eval import (
    FIXTURES_PATH,
    METRIC_DEFINITION,
    live_prereq_error,
    load_eval_fixtures,
    run_live_comparison,
    run_mock_comparison,
)

_REAL_SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,})")


class KnowledgeGraphEvalTests(unittest.TestCase):
    def test_recorded_fixtures_are_complete_and_sanitized(self) -> None:
        self.assertTrue(FIXTURES_PATH.is_file())
        cases = load_eval_fixtures()
        self.assertGreaterEqual(len(cases), 10)
        defective = [c for c in cases if c["expected_verdict_bucket"] == "reject"]
        clean = [c for c in cases if c["expected_verdict_bucket"] == "accept"]
        self.assertGreaterEqual(len(defective), 5)
        self.assertGreaterEqual(len(clean), 3)
        raw_text = FIXTURES_PATH.read_text(encoding="utf-8")
        self.assertIsNone(_REAL_SECRET_RE.search(raw_text))

    def test_offline_mock_comparison_improves_reliability_with_zero_false_positives(self) -> None:
        report = run_mock_comparison()
        self.assertEqual(report["mode"], "mock")
        self.assertTrue(report["mock_eval"])
        self.assertEqual(report["metric"]["name"], METRIC_DEFINITION["name"])

        wo = report["without_kg"]["summary"]
        wi = report["with_kg"]["summary"]
        delta = report["delta"]

        self.assertEqual(wo["total_prs"], wi["total_prs"])
        self.assertEqual(wi["false_positive_rate"], 0.0)
        self.assertGreater(wi["reliability_score"], wo["reliability_score"])
        self.assertGreater(wi["outcome_agreement"], wo["outcome_agreement"])
        self.assertGreater(wi["finding_recall"], wo["finding_recall"])
        self.assertGreater(wi["placement_accuracy"], wo["placement_accuracy"])
        self.assertGreater(delta["reliability_score"], 0.25)

    def test_live_eval_skips_cleanly_without_provider_keys(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNotNone(live_prereq_error())
            result = run_live_comparison()
            self.assertTrue(result.get("skipped"))

    @unittest.skipUnless(
        bool(os.getenv("ARIA_RUN_LIVE_KG_EVAL"))
        and any((os.getenv(k) or "").strip() for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY")),
        "Live KG eval requires ARIA_RUN_LIVE_KG_EVAL=1 and a real provider API key (skipped in CI).",
    )
    def test_live_model_eval_local_only(self) -> None:
        report = run_live_comparison(pr_filter=[54805, 55070])
        self.assertFalse(report.get("skipped"))
        self.assertIn("reliability_score", report["with_kg"]["summary"])


if __name__ == "__main__":
    unittest.main()
