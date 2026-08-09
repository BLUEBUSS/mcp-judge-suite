"""M1 单测: RewardScorer 基类 + 注册表 + 聚合."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from reward import (  # noqa: E402
    RewardScorer,
    ScoreResult,
    ScorerConfig,
    ScorerRegistry,
    aggregate_scores,
    register_scorer,
)
from reward.generator import load_scorer_from_yaml, load_yaml  # noqa: E402


# ==========================================================================
# helper: 定义两个测试用 scorer
# ==========================================================================
@register_scorer("_TestFormatScorer")
class _TestFormatScorer(RewardScorer):
    def score(self, response, input_extra_info, kwargs):
        keyword = kwargs.get("keyword", "")
        val = 1.0 if keyword and keyword in response else 0.0
        return ScoreResult(scores={"score": val}, extra_info={"keyword": keyword})


@register_scorer("_TestStyleScorer")
class _TestStyleScorer(RewardScorer):
    def score(self, response, input_extra_info, kwargs):
        return ScoreResult(scores={"score": 0.5})


# ==========================================================================
# 用例
# ==========================================================================
class TestScoreResult(unittest.TestCase):
    def test_default(self):
        r = ScoreResult()
        self.assertEqual(r.scores, {})
        self.assertEqual(r.extra_info, {})

    def test_dump(self):
        r = ScoreResult(scores={"score": 1.0}, extra_info={"reason": "ok"})
        d = r.model_dump()
        self.assertEqual(d["scores"]["score"], 1.0)
        self.assertEqual(d["extra_info"]["reason"], "ok")


class TestRegistry(unittest.TestCase):
    def test_registered(self):
        self.assertIn("_TestFormatScorer", ScorerRegistry)
        self.assertIn("_TestStyleScorer", ScorerRegistry)

    def test_reject_non_subclass(self):
        with self.assertRaises(TypeError):
            @register_scorer("_bad")  # noqa: F841
            class _Bad:  # type: ignore
                pass


class TestHelpers(unittest.TestCase):
    def setUp(self):
        self.s = _TestFormatScorer(params={})

    def test_extract_final_response(self):
        text = "<think>hidden</think>final answer"
        self.assertEqual(self.s.extract_final_response(text), "final answer")

    def test_extract_final_response_no_think(self):
        self.assertEqual(self.s.extract_final_response("  hello  "), "hello")

    def test_preprocess_strip_trailing_xml(self):
        text = "<think>x</think>main body<direct_answer>ans</direct_answer>"
        self.assertEqual(self.s.preprocess_response(text), "main body")

    def test_safe_json_loads_direct(self):
        self.assertEqual(RewardScorer.safe_json_loads('{"a": 1}'), {"a": 1})

    def test_safe_json_loads_markdown(self):
        text = "```json\n{\"a\": 2}\n```"
        self.assertEqual(RewardScorer.safe_json_loads(text), {"a": 2})

    def test_safe_json_loads_with_think(self):
        text = "<think>reasoning</think>{\"a\": 3}"
        self.assertEqual(RewardScorer.safe_json_loads(text), {"a": 3})

    def test_safe_json_loads_bad(self):
        self.assertIsNone(RewardScorer.safe_json_loads("not json"))

    def test_llm_api_is_bundled_in_reward_package(self):
        from reward import llm_api

        self.assertTrue(callable(llm_api.call_api))
        self.assertEqual(
            os.path.basename(os.path.dirname(llm_api.__file__)),
            "reward",
        )

    def test_safe_float(self):
        self.assertEqual(RewardScorer.safe_float("1.5"), 1.5)
        self.assertEqual(RewardScorer.safe_float("bad", default=0.0), 0.0)

    def test_strip_xml(self):
        # 文档定义: 成对标签连内容整块删除, 孤立单标签仅删标签
        self.assertEqual(RewardScorer.strip_xml("<p>hi</p>"), "")
        self.assertEqual(RewardScorer.strip_xml("a<br/>b"), "ab")
        self.assertEqual(RewardScorer.strip_xml("keep<p>drop</p>tail"), "keeptail")

    def test_to_json_str(self):
        s = RewardScorer.to_json_str({"a": [1, 2]})
        self.assertEqual(json.loads(s), {"a": [1, 2]})

    def test_load_prompt_template_cache(self):
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False,
                                         encoding="utf-8") as f:
            f.write("hello {{x}}")
            path = f.name
        try:
            t1 = RewardScorer.load_prompt_template(path)
            t2 = RewardScorer.load_prompt_template(path)
            self.assertEqual(t1, "hello {{x}}")
            self.assertIs(t1, t2)  # 缓存命中: 同一 str 对象
            filled = RewardScorer.fill_prompt_template(t1, {"{{x}}": "world"})
            self.assertEqual(filled, "hello world")
        finally:
            os.unlink(path)

    def test_load_prompt_template_empty(self):
        with self.assertRaises(ValueError):
            RewardScorer.load_prompt_template("")

    def test_load_prompt_template_missing(self):
        with self.assertRaises(FileNotFoundError):
            RewardScorer.load_prompt_template("/tmp/definitely_not_exist_xxx.md")

    def test_run_with_deadline_timeout(self):
        def slow():
            time.sleep(2)
            return "done"
        got = RewardScorer.run_with_deadline(slow, 0.1, "fallback", "test")
        self.assertEqual(got, "fallback")

    def test_run_with_deadline_ok(self):
        got = RewardScorer.run_with_deadline(lambda: "ok", 1.0, "fb", "test")
        self.assertEqual(got, "ok")


class TestScorerScore(unittest.TestCase):
    def test_format_scorer_pass(self):
        s = _TestFormatScorer(params={})
        r = s.score("hello world", {}, {"keyword": "world"})
        self.assertEqual(r.scores["score"], 1.0)

    def test_format_scorer_fail(self):
        s = _TestFormatScorer(params={})
        r = s.score("hello", {}, {"keyword": "world"})
        self.assertEqual(r.scores["score"], 0.0)


class TestYamlLoading(unittest.TestCase):
    def _write_yaml(self, tmpdir: str, name: str, body: dict) -> str:
        import yaml
        path = os.path.join(tmpdir, name)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(body, f)
        return path

    def test_load_yaml_ok(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_yaml(td, "s.yaml", {
                "model_name": "score_x",
                "scorer": "_TestFormatScorer",
                "name": "fmt_test",
                "type": "format",
                "enabled": True,
                "data_source_filter": ["mcp_eval"],
                "params": {"foo": "bar"},
            })
            cfg = load_yaml(path)
            self.assertEqual(cfg.name, "fmt_test")
            self.assertTrue(cfg.is_applicable("mcp_eval"))
            self.assertFalse(cfg.is_applicable("other"))

    def test_load_yaml_missing_field(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_yaml(td, "s.yaml", {"model_name": "x"})
            with self.assertRaises(ValueError):
                load_yaml(path)

    def test_load_scorer_instance(self):
        # scorer 已在文件顶部通过 register 装饰器注册, 无需再 import
        with tempfile.TemporaryDirectory() as td:
            import yaml
            path = os.path.join(td, "s.yaml")
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump({
                    "model_name": "does_not_matter",  # import 失败会 warn 不 raise
                    "scorer": "_TestFormatScorer",
                    "name": "fmt_test",
                    "type": "format",
                    "params": {},
                }, f)
            cfg, inst = load_scorer_from_yaml(path)
            self.assertIsInstance(inst, _TestFormatScorer)
            self.assertEqual(cfg.type, "format")

    def test_empty_filter_matches_all(self):
        cfg = ScorerConfig(model_name="x", scorer="y", name="n", type="format")
        self.assertTrue(cfg.is_applicable("anything"))


class TestAggregate(unittest.TestCase):
    def _cfg(self, name, type_, enabled=True, weight=1.0):
        return ScorerConfig(
            model_name="x",
            scorer="y",
            name=name,
            type=type_,
            enabled=enabled,
            params={"weight": weight},
        )

    def test_all_pass(self):
        per = [
            (self._cfg("a", "main"), ScoreResult(scores={"score": 1.0})),
            (self._cfg("b", "format"), ScoreResult(scores={"score": 1.0})),
        ]
        agg = aggregate_scores(per)
        self.assertEqual(agg["main_product"], 1.0)
        self.assertEqual(agg["total"], 1.0)

    def test_any_zero_zeros_product(self):
        per = [
            (self._cfg("a", "main"), ScoreResult(scores={"score": 1.0})),
            (self._cfg("b", "format"), ScoreResult(scores={"score": 0.0})),
        ]
        agg = aggregate_scores(per)
        self.assertEqual(agg["main_product"], 0.0)

    def test_style_weighted_sum(self):
        per = [
            (self._cfg("a", "main"), ScoreResult(scores={"score": 1.0})),
            (self._cfg("s1", "style", weight=0.3),
             ScoreResult(scores={"score": 1.0})),
            (self._cfg("s2", "style", weight=0.7),
             ScoreResult(scores={"score": 0.5})),
        ]
        agg = aggregate_scores(per)
        self.assertAlmostEqual(agg["style_sum"], 0.3 + 0.35)
        self.assertAlmostEqual(agg["total"], 1.0 + 0.65)

    def test_disabled_main_skipped(self):
        per = [
            (self._cfg("a", "main", enabled=False),
             ScoreResult(scores={"score": 0.0})),
            (self._cfg("b", "format"), ScoreResult(scores={"score": 1.0})),
        ]
        agg = aggregate_scores(per)
        # a 被 skip, 只有 b 参与 -> 1.0
        self.assertEqual(agg["main_product"], 1.0)


if __name__ == "__main__":
    unittest.main()
