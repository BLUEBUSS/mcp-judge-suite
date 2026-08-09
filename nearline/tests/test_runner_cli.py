"""Runner CLI behavior tests."""
from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

from runner.cli import (
    MAX_SCORE_WORKERS,
    _append_error_audit,
    _load_scorers,
    build_llm_overrides,
    normalize_workers,
)


class TestRunnerWorkers(unittest.TestCase):
    def test_caps_workers_at_process_limit(self):
        self.assertEqual(MAX_SCORE_WORKERS, 32)
        self.assertEqual(normalize_workers(64), 32)

    def test_keeps_workers_below_limit(self):
        self.assertEqual(normalize_workers(24), 24)

    def test_rejects_non_positive_workers(self):
        with self.assertRaisesRegex(ValueError, "workers 必须大于 0"):
            normalize_workers(0)

    def test_markdown_report_contains_error_audit_summary(self):
        lines = []
        _append_error_audit(lines, Counter({("mcp_subjective", "contract missing"): 2}))

        report = "\n".join(lines)
        self.assertIn("## 错误审计汇总", report)
        self.assertIn("mcp_subjective: 2 次 · contract missing", report)

    def test_cli_overrides_reach_loaded_scorer_instance(self):
        root = Path(__file__).resolve().parents[1]
        overrides = build_llm_overrides("cli-url", "cli-key", "cli-model")

        loaded = _load_scorers(
            [str(root / "configs/score_mcp_component_format.yaml"),
             str(root / "configs/score_mcp_subjective.yaml")],
            overrides,
        )

        _, scorer = loaded[1]
        self.assertEqual(scorer.params["mcp_judge_url"], "cli-url")
        self.assertEqual(scorer.params["mcp_judge_key"], "cli-key")
        self.assertEqual(scorer.params["mcp_judge_model"], "cli-model")

    def test_cli_llm_values_override_generic_and_mcp_judge_keys(self):
        overrides = build_llm_overrides("cli-url", "cli-key", "cli-model")
        self.assertEqual(overrides["url"], "cli-url")
        self.assertEqual(overrides["mcp_judge_url"], "cli-url")
        self.assertEqual(overrides["key"], "cli-key")
        self.assertEqual(overrides["mcp_judge_key"], "cli-key")
        self.assertEqual(overrides["model"], "cli-model")
        self.assertEqual(overrides["mcp_judge_model"], "cli-model")


if __name__ == "__main__":
    unittest.main()
