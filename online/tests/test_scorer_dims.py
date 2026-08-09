"""合并主观打分器单测 (mock LLM). 一次调用评估 fluency/relevance/repeat 三维度."""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest.mock import patch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from reward.scores.score_mcp_subjective import (  # noqa: E402
    MCPSubjectiveScorer,
    _deterministic_adjacent_repeat_ratio,
)


def _make(**over):
    params = {
        "prompt_template": os.path.join(_ROOT, "reward/prompts/subjective.md"),
        "mcp_judge_url": "http://mock",
        "mcp_judge_key": "mock",
        "mcp_judge_model": "gemma-4-26B-A4B-it",
        "deadline_s": 30,
    }
    params.update(over)
    return MCPSubjectiveScorer(params=params)


def _judge(fluency=90, relevance=90, repeat=0, mount=True):
    return {
        "mount": {
            "pass": mount,
            "should_mount": True,
            "reason": "m",
        },
        "fluency": {"score": fluency, "reason": "f"},
        "relevance": {"score": relevance, "reason": "r"},
        "repeat": {"count": repeat, "matches": [], "reason": "rp"},
    }


MOUNTED_RESPONSE = (
    "<guide>参考以下商品</guide>"
    "<component_name>mcp_server_youxuan</component_name>"
)


class TestMCPSubjective(unittest.TestCase):
    def test_prompt_loads_three_dims(self):
        s = _make()
        self.assertIn("挂载正确性", s.prompt_template)
        self.assertIn("融合度", s.prompt_template)
        self.assertIn("需求满足度", s.prompt_template)
        self.assertIn("重复度", s.prompt_template)

    def test_all_pass(self):
        s = _make()
        j = _judge(90, 90, 0)
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "q"}, {})
        self.assertEqual(r.scores["score"], 1.0)
        self.assertTrue(r.extra_info["pass"])

    def test_fail_fluency(self):
        s = _make()
        j = _judge(45, 90, 0)
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "q"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertIn("fluency", r.extra_info["reason"])

    def test_fail_relevance(self):
        s = _make()
        j = _judge(90, 30, 0)
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "q"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertIn("relevance", r.extra_info["reason"])

    def test_pm_relevance_threshold_accepts_minor_list_mismatch_at_55(self):
        s = _make(relevance_threshold=55)
        j = _judge(85, 55, 0, mount=True)
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "商品排行"}, {})
        self.assertEqual(r.scores["score"], 1.0)

    def test_prompt_contains_ambiguous_query_and_accessory_guardrails(self):
        s = _make()
        self.assertIn("不得自行补出购物意图", s.prompt_template)
        self.assertIn("设备功能或设置方法", s.prompt_template)

    def test_prompt_contains_pm_extension_and_item_check_contract(self):
        s = _make()
        self.assertIn("同实体或同品牌的广告扩展", s.prompt_template)
        self.assertIn("回答主需后的互动补充", s.prompt_template)
        self.assertIn('"item_checks"', s.prompt_template)

    def test_explicit_guide_brand_rejects_one_mixed_brand_item(self):
        s = _make(component_brand_guard=True)
        j = _judge(90, 95, 0, mount=True)
        response = (
            "<guide>汉鼎部分热门鱼竿参考</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        mcp_data = json.dumps(
            {
                "component_name": "mcp_server_youxuan",
                "component_content": (
                    "第1件商品\n品牌: 汉鼎一号\n"
                    "第2件商品\n品牌: 汉鼎一号\n"
                    "第3件商品\n品牌: 野钓\n"
                ),
            },
            ensure_ascii=False,
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                response,
                {"user_query": "十大名牌正品鱼竿", "mcp_data": mcp_data},
                {},
            )
        self.assertEqual(r.scores["score"], 0.0)
        self.assertFalse(r.extra_info["component_brand_pass"])
        self.assertIn("野钓", r.extra_info["component_brand_reason"])

    def test_generic_guide_allows_mixed_brand_recommendations(self):
        s = _make(component_brand_guard=True)
        j = _judge(90, 95, 0, mount=True)
        response = (
            "<guide>热门入门款可参考</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        mcp_data = json.dumps(
            {
                "component_name": "mcp_server_youxuan",
                "component_content": (
                    "第1件商品\n品牌: 汉鼎一号\n"
                    "第2件商品\n品牌: 野钓\n"
                ),
            },
            ensure_ascii=False,
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                response,
                {"user_query": "十大名牌正品鱼竿", "mcp_data": mcp_data},
                {},
            )
        self.assertEqual(r.scores["score"], 1.0)
        self.assertTrue(r.extra_info["component_brand_pass"])

    def test_false_item_check_is_diagnostic_for_generic_guide(self):
        s = _make()
        j = _judge(90, 90, 0, mount=True)
        j["relevance"]["item_checks"] = [
            {"item": 1, "match": True, "reason": "匹配"},
            {"item": 2, "match": False, "reason": "品类不匹配"},
        ]
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                MOUNTED_RESPONSE,
                {"user_query": "清河菜豆腐特产"},
                {},
            )
        self.assertEqual(r.scores["score"], 1.0)
        self.assertFalse(r.extra_info["component_item_checks_pass"])
        self.assertIn("第2件", r.extra_info["component_item_checks_reason"])

    def test_explicit_guide_product_rejects_one_different_product_title(self):
        s = _make(component_title_guard=True)
        j = _judge(90, 95, 0, mount=True)
        response = (
            "<guide>想尝尝清河菜豆腐？可以看看这些速食礼盒</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        mcp_data = json.dumps(
            {
                "component_name": "mcp_server_youxuan",
                "component_content": (
                    "第1件商品\n商品标题: 清河菜豆腐速食粥粉礼盒\n"
                    "第2件商品\n商品标题: 清河菜豆腐早餐速食礼盒\n"
                    "第3件商品\n商品标题: 河北清河曲家牛肉一斤装\n"
                ),
            },
            ensure_ascii=False,
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                response,
                {"user_query": "清河县必买十大特产", "mcp_data": mcp_data},
                {},
            )
        self.assertEqual(r.scores["score"], 0.0)
        self.assertFalse(r.extra_info["component_title_pass"])
        self.assertIn("河北清河曲家牛肉", r.extra_info["component_title_reason"])

    def test_blank_brand_does_not_consume_the_next_price_field(self):
        s = _make(component_brand_guard=True)
        j = _judge(90, 90, 0, mount=True)
        response = (
            "<guide>相关商品和价格参考</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        mcp_data = json.dumps(
            {
                "component_name": "mcp_server_youxuan",
                "component_content": (
                    "第1件商品\n品牌: 罗恩\n价格: 52.16元\n"
                    "第2件商品\n品牌: \n价格: 32.9元\n"
                    "第3件商品\n品牌: 源叶\n价格: 222元\n"
                ),
            },
            ensure_ascii=False,
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                response,
                {"user_query": "盐酸普拉克索价格", "mcp_data": mcp_data},
                {},
            )
        self.assertEqual(r.scores["score"], 1.0)
        self.assertTrue(r.extra_info["component_brand_pass"])

    def test_category_word_inside_brand_is_not_treated_as_guide_brand(self):
        s = _make(component_brand_guard=True)
        j = _judge(90, 95, 0, mount=True)
        response = (
            "<guide>看看这些热门榴莲</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        mcp_data = json.dumps(
            {
                "component_name": "mcp_server_youxuan",
                "component_content": (
                    "第1件商品\n商品标题: 京鲜生进口金枕鲜榴莲\n品牌: 京鲜生\n"
                    "第2件商品\n商品标题: 金枕巴掌榴莲\n品牌: 巴掌榴莲\n"
                    "第3件商品\n商品标题: 京鲜生金枕榴莲礼盒\n品牌: 京鲜生\n"
                ),
            },
            ensure_ascii=False,
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                response,
                {"user_query": "最近很火的榴莲", "mcp_data": mcp_data},
                {},
            )
        self.assertEqual(r.scores["score"], 1.0)
        self.assertTrue(r.extra_info["component_brand_pass"])

    def test_explicit_nonlocal_disclaimer_cannot_weaken_query_region(self):
        s = _make()
        j = _judge(90, 90, 0, mount=True)
        response = (
            "楚雄本地专业厂家较少，建议联系外地专业厂家发货安装。\n"
            "<guide>看看平台上的铅门款式和报价参考</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(
                response,
                {"user_query": "楚雄铅门生产厂家"},
                {},
            )
        self.assertEqual(r.scores["score"], 0.0)
        self.assertFalse(r.extra_info["component_region_pass"])
        self.assertIn("楚雄", r.extra_info["component_region_reason"])

    def test_fail_repeat(self):
        s = _make()
        j = _judge(90, 90, 1)
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "q"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertIn("repeat", r.extra_info["reason"])

    def test_unmounted_and_correctly_skipped_ignores_guide_dimensions(self):
        s = _make()
        j = _judge(0, 0, 1, mount=True)
        j["mount"]["should_mount"] = False
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score("没有组件的正常回答", {"user_query": "歧义词"}, {})
        self.assertEqual(r.scores["score"], 1.0)
        self.assertFalse(r.extra_info["actual_mount"])
        self.assertTrue(r.extra_info["mount_pass"])

    def test_unmounted_but_should_mount_fails(self):
        s = _make()
        j = _judge(90, 90, 0, mount=False)
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score("没有组件的回答", {"user_query": "日期差计算器"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertIn("mount", r.extra_info["reason"])

    def test_mounted_but_semantically_wrong_fails(self):
        s = _make()
        j = _judge(90, 90, 0, mount=False)
        j["mount"]["should_mount"] = False
        response = "<guide>看商品</guide><component_name>mcp_server_youxuan</component_name>"
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(response, {"user_query": "Trojan 病毒"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertTrue(r.extra_info["actual_mount"])
        self.assertFalse(r.extra_info["mount_pass"])

    def test_pm_mode_treats_repeat_as_guide_diagnostic_not_separate_veto(self):
        s = _make(repeat_is_blocking=False)
        j = _judge(85, 90, 1, mount=True)
        response = "<guide>参考以下商品</guide><component_name>mcp_server_youxuan</component_name>"
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(response, {"user_query": "买香蕉"}, {})
        self.assertEqual(r.scores["score"], 1.0)
        self.assertFalse(r.extra_info["repeat_is_blocking"])

    def test_adjacent_guide_paraphrase_is_detected_as_repeat(self):
        response = (
            "要是你想更直观看看有刷电机怎么转、电刷怎么换向，"
            "可以跑一下这个小工具：\n"
            "<guide>想看看有刷电机为啥转、电刷怎么换向</guide>"
            "<component_name>mcp_viz_electromagnetics</component_name>"
        )
        self.assertGreaterEqual(
            _deterministic_adjacent_repeat_ratio(
                "想看看有刷电机为啥转、电刷怎么换向", response
            ),
            0.45,
        )

    def test_similar_earlier_sentence_is_not_adjacent_repeat(self):
        response = (
            "想详细了解拳击擂台布局和得分方式，可以查看演示工具。\n"
            "后面继续介绍比赛录像、官方平台和信息甄别方式。\n"
            "<guide>想了解拳击擂台布局和得分规则可以点击查看</guide>"
            "<component_name>mcp_viz_sports</component_name>"
        )
        self.assertLess(
            _deterministic_adjacent_repeat_ratio(
                "想了解拳击擂台布局和得分规则可以点击查看", response
            ),
            0.45,
        )

    def test_active_config_blocks_deterministic_adjacent_repeat(self):
        s = _make(
            repeat_is_blocking=True,
            repeat_adjacent_ratio_threshold=0.45,
        )
        j = _judge(90, 90, 0, mount=True)
        response = (
            "下面这些是近期能搜到的商品示例，价格和库存会随时变。\n"
            "<guide>下面这些是近期能搜到的款，价格、库存随时会变</guide>"
            "<component_name>mcp_server_youxuan</component_name>"
        )
        with patch.object(
            MCPSubjectiveScorer,
            "call_llm_with_deadline",
            return_value=(j, json.dumps(j)),
        ):
            r = s.score(response, {"user_query": "服装品牌"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertGreaterEqual(r.extra_info["repeat_adjacent_ratio"], 0.45)

    def test_mount_pass_is_derived_from_should_mount_and_actual_mount(self):
        s = _make()
        # 弱模型可能把 pass 写错；should_mount=false + 实际已挂载必须失败。
        j = _judge(90, 90, 0, mount=True)
        j["mount"]["should_mount"] = False
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "MIFFY"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertFalse(r.extra_info["mount_pass"])

    def test_should_mount_without_actual_mount_fails_even_if_model_pass_true(self):
        s = _make()
        j = _judge(100, 100, 0, mount=True)
        j["mount"]["should_mount"] = True
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score("未挂载组件", {"user_query": "日期差计算器"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertFalse(r.extra_info["mount_pass"])

    def test_correct_non_mount_passes_even_if_model_pass_field_is_false(self):
        s = _make()
        j = _judge(0, 0, 1, mount=False)
        j["mount"]["should_mount"] = False
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(j, json.dumps(j))):
            r = s.score("未挂载组件", {"user_query": "Trojan 病毒"}, {})
        self.assertEqual(r.scores["score"], 1.0)
        self.assertTrue(r.extra_info["mount_pass"])

    def test_parse_failure(self):
        s = _make()
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(None, "not json")):
            r = s.score("resp", {"user_query": "q"}, {})
        self.assertEqual(r.scores["score"], 0.0)
        self.assertIn("_error", r.extra_info)

    def test_repairs_trailing_commas_from_weak_model_json(self):
        s = _make()
        raw = """```json
        {
          "mount": {"should_mount": true, "reason": "直接匹配",},
          "fluency": {"score": 90, "reason": "自然",},
          "relevance": {"score": 90, "reason": "匹配",},
          "repeat": {"count": 0, "matches": [], "reason": "无",},
        }
        ```"""
        with patch.object(MCPSubjectiveScorer, "call_llm_with_deadline",
                          return_value=(None, raw)):
            r = s.score(MOUNTED_RESPONSE, {"user_query": "买香蕉"}, {})
        self.assertEqual(r.scores["score"], 1.0)
        self.assertTrue(r.extra_info["mount_pass"])


if __name__ == "__main__":
    unittest.main()
