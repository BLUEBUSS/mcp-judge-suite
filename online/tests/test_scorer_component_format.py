"""M3 单测: MCPComponentFormatScorer."""
from __future__ import annotations

import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from reward.scores.score_mcp_component_format import (  # noqa: E402
    CAT_MISS,
    CAT_NOT_LINE,
    CAT_NOT_LAST,
    CAT_DUP,
    CAT_OK,
    CAT_UNKNOWN_COMP,
    CAT_UNMOUNTED_ALLOWED,
    MCPComponentFormatScorer,
    classify,
    extract_input_whitelist_from_mcp_data,
)
from reward.generator import load_scorer_from_yaml  # noqa: E402


class TestExtractWhitelist(unittest.TestCase):
    def test_single_dict(self):
        data = json.dumps({"component_name": "mcp_x", "component_content": "..."})
        self.assertEqual(extract_input_whitelist_from_mcp_data(data), {"mcp_x"})

    def test_list(self):
        data = json.dumps([{"component_name": "a"}, {"component_name": "b"}])
        self.assertEqual(extract_input_whitelist_from_mcp_data(data), {"a", "b"})

    def test_empty(self):
        self.assertEqual(extract_input_whitelist_from_mcp_data(""), set())

    def test_bad_json_fallback(self):
        raw = '{"component_name": "mcp_ok", other bad'
        self.assertEqual(extract_input_whitelist_from_mcp_data(raw), {"mcp_ok"})


class TestClassify(unittest.TestCase):
    def test_ok(self):
        text = (
            "# 标题\n"
            "正文内容\n"
            "<guide>前置引导</guide><component_name>mcp_x</component_name>\n"
        )
        primary, issues, pairs = classify(text, input_components={"mcp_x"})
        self.assertEqual(primary, CAT_OK)
        self.assertEqual(issues, [CAT_OK])
        self.assertEqual(len(pairs), 1)

    def test_missing(self):
        text = "# 标题\n\n没有挂载\n"
        primary, issues, _ = classify(text, input_components={"mcp_x"})
        self.assertEqual(primary, CAT_MISS)
        self.assertIn(CAT_UNMOUNTED_ALLOWED, issues)

    def test_unknown_comp(self):
        text = (
            "# 标题\n"
            "正文\n"
            "<guide>g</guide><component_name>hacker</component_name>\n"
        )
        primary, issues, _ = classify(text, input_components={"mcp_x"})
        self.assertIn(CAT_UNKNOWN_COMP, issues)
        self.assertNotEqual(primary, CAT_OK)

    def test_not_line(self):
        text = (
            "# 标题\n"
            "正文 <guide>g</guide><component_name>mcp_x</component_name> 其他文字\n"
        )
        primary, issues, _ = classify(text, input_components={"mcp_x"})
        self.assertIn(CAT_NOT_LINE, issues)


class TestScorer(unittest.TestCase):
    def setUp(self):
        self.s = MCPComponentFormatScorer(params={})

    def _mcp(self, name):
        return json.dumps({"component_name": name, "component_content": "..."})

    def test_pass(self):
        text = (
            "# 结果\n正文\n"
            "<guide>推荐</guide><component_name>mcp_a</component_name>\n"
        )
        r = self.s.score(text, {"mcp_data": self._mcp("mcp_a")}, {})
        self.assertEqual(r.scores["score"], 1.0)
        self.assertEqual(r.extra_info["primary_cat"], CAT_OK)

    def test_fail_missing(self):
        r = self.s.score("普通文本没有挂载", {"mcp_data": self._mcp("mcp_a")}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertEqual(r.extra_info["primary_cat"], CAT_MISS)

    def test_relaxed_line(self):
        text = (
            "# 结果\n正文\n"
            "prefix <guide>g</guide><component_name>mcp_a</component_name> suffix\n"
        )
        strict = self.s.score(text, {"mcp_data": self._mcp("mcp_a")},
                              {"strict_line": True})
        relaxed = self.s.score(text, {"mcp_data": self._mcp("mcp_a")},
                               {"strict_line": False})
        self.assertEqual(strict.scores["score"], 0.0)
        self.assertEqual(relaxed.scores["score"], 1.0)

    def test_relaxed_line_can_be_configured_in_scorer_params(self):
        text = (
            "# 结果\n正文\n"
            "prefix <guide>g</guide><component_name>mcp_a</component_name> suffix\n"
        )
        scorer = MCPComponentFormatScorer(params={"strict_line": False})
        result = scorer.score(text, {"mcp_data": self._mcp("mcp_a")}, {})
        self.assertEqual(result.extra_info["primary_cat"], CAT_NOT_LINE)
        self.assertEqual(result.scores["score"], 1.0)

    def test_relaxed_placement_allows_mount_before_section_tail(self):
        text = (
            "# 结果\n正文\n"
            "<guide>g</guide><component_name>mcp_a</component_name>\n"
            "补充说明\n"
        )
        strict = MCPComponentFormatScorer(params={"strict_placement": True})
        relaxed = MCPComponentFormatScorer(params={"strict_placement": False})
        strict_result = strict.score(
            text, {"mcp_data": self._mcp("mcp_a")}, {},
        )
        relaxed_result = relaxed.score(
            text, {"mcp_data": self._mcp("mcp_a")}, {},
        )
        self.assertEqual(strict_result.extra_info["primary_cat"], CAT_NOT_LAST)
        self.assertEqual(strict_result.scores["score"], 0.0)
        self.assertEqual(relaxed_result.scores["score"], 1.0)

    def test_relaxed_layout_does_not_allow_missing_mount(self):
        scorer = MCPComponentFormatScorer(params={
            "strict_line": False,
            "strict_placement": False,
        })
        result = scorer.score(
            "普通文本没有挂载", {"mcp_data": self._mcp("mcp_a")}, {},
        )
        self.assertEqual(result.extra_info["primary_cat"], CAT_MISS)
        self.assertEqual(result.scores["score"], 0.0)

    def test_eval_mode_leaves_unmounted_semantics_to_subjective_judge(self):
        scorer = MCPComponentFormatScorer(params={
            "strict_line": False,
            "strict_placement": False,
            "require_mount": False,
        })
        result = scorer.score(
            "普通文本没有挂载", {"mcp_data": self._mcp("mcp_a")}, {},
        )
        self.assertEqual(result.extra_info["primary_cat"], CAT_MISS)
        self.assertEqual(result.extra_info["blocking_issues"], [])
        self.assertEqual(result.scores["score"], 1.0)

    def test_eval_mode_can_allow_repeated_valid_component_mounts(self):
        text = (
            "# 两档推荐\n"
            "<guide>第一档</guide><component_name>mcp_a</component_name>\n"
            "<guide>第二档</guide><component_name>mcp_a</component_name>\n"
        )
        scorer = MCPComponentFormatScorer(params={
            "strict_line": False,
            "strict_placement": False,
            "strict_unique": False,
        })
        result = scorer.score(text, {"mcp_data": self._mcp("mcp_a")}, {})
        self.assertIn(CAT_DUP, result.extra_info["all_issues"])
        self.assertNotIn(CAT_DUP, result.extra_info["blocking_issues"])
        self.assertEqual(result.scores["score"], 1.0)

    def test_active_gold_alignment_config_requires_candidate_mcp_to_be_mounted(self):
        config_path = os.path.join(
            _ROOT, "configs", "score_mcp_component_format.yaml",
        )
        config, scorer = load_scorer_from_yaml(config_path)
        result = scorer.score(
            "普通文本没有挂载",
            {"mcp_data": self._mcp("mcp_a")},
            {},
        )
        self.assertTrue(config.params["require_mount"])
        self.assertIn(CAT_MISS, result.extra_info["blocking_issues"])
        self.assertEqual(result.scores["score"], 0.0)

    def test_whitelist_from_kwargs(self):
        text = (
            "# T\n正文\n"
            "<guide>g</guide><component_name>mcp_a</component_name>\n"
        )
        # 不给 mcp_data, 用 kwargs.input_whitelist
        r = self.s.score(text, {}, {"input_whitelist": ["mcp_a"]})
        self.assertEqual(r.scores["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
