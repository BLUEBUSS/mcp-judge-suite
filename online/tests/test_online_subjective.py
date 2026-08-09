from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reward.scores.score_online_mcp_subjective import (
    OnlineMCPSubjectiveScorer,
    _online_adjacent_repeat_ratio,
)

ROOT = Path(__file__).parents[1]


def _make(**overrides) -> OnlineMCPSubjectiveScorer:
    params = {
        "prompt_template": str(
            ROOT / "reward" / "prompts" / "online_subjective.md"
        ),
        "mcp_judge_url": "http://mock",
        "mcp_judge_key": "mock",
        "mcp_judge_model": "gemma-4-26B-A4B-it",
        "deadline_s": 30,
        "fluency_threshold": 60,
        "relevance_threshold": 55,
        "repeat_is_blocking": True,
    }
    params.update(overrides)
    return OnlineMCPSubjectiveScorer(params=params)


def _candidate(content: str = "第1件商品\n品牌: 秦池\n价格: 168元"):
    return {
        "id": "MCP_1",
        "title": "秦池特曲52度价格",
        "source": "mcp-server-youxuan",
        "content": content,
    }


def _judge(fluency=90, relevance=90, repeat=0):
    return {
        "fluency": {"score": fluency, "reason": "衔接自然"},
        "relevance": {
            "score": relevance,
            "item_checks": [
                {"item": 1, "match": True, "reason": "内容匹配"}
            ],
            "reason": "卡片匹配",
        },
        "repeat": {"count": repeat, "matches": [], "reason": "未发现重复"},
    }


def _extra(candidate=None):
    candidates = [] if candidate is None else [candidate]
    return {
        "user_query": "秦池特曲52度价格表",
        "candidate_ids": [item["id"] for item in candidates],
        "mcp_candidates": candidates,
        "mcp_data": json.dumps(candidates, ensure_ascii=False),
    }


def test_prompt_describes_online_marker_and_not_xml_contract() -> None:
    scorer = _make()

    assert "[MCP_n]" in scorer.prompt_template
    assert "卡片前最近的完整引导语" in scorer.prompt_template
    assert "<component_name>" not in scorer.prompt_template


def test_prompt_treats_capacity_difference_as_soft_for_open_product_reference() -> None:
    scorer = _make()

    assert "容量、克重、件数等规格差异属于可接受的同商品替代" in (
        scorer.prompt_template
    )
    assert "杏花村225ml两瓶" in scorer.prompt_template
    assert "不同容量的杏花村同类酒品" in scorer.prompt_template


def test_prompt_keeps_explicit_capability_hard_despite_reference_suffix() -> None:
    scorer = _make()

    assert "句末再写“商品参考/类型参考”不能冲掉前文的明确承诺" in (
        scorer.prompt_template
    )
    assert "支持4G/5G且具备VoLTE" in scorer.prompt_template
    assert "2G老年机" in scorer.prompt_template


def test_no_candidate_and_no_mount_passes_without_llm_call() -> None:
    scorer = _make()
    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
    ) as call:
        result = scorer.score("普通回答", _extra(), {})

    call.assert_not_called()
    assert result.scores["score"] == 1.0
    assert result.extra_info["skipped"] is True


def test_numpy_candidate_array_from_parquet_is_supported() -> None:
    scorer = _make()
    judge = _judge()
    extra = _extra(_candidate())
    extra["mcp_candidates"] = np.array(
        extra["mcp_candidates"],
        dtype=object,
    )

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n以下是商品参考：\n[MCP_1]",
            extra,
            {},
        )

    assert result.scores["score"] == 1.0


def test_all_subjective_dimensions_pass() -> None:
    scorer = _make()
    judge = _judge()
    response = "价格因规格而异。\n以下为部分商品参考：\n[MCP_1]"

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge, ensure_ascii=False)),
    ):
        result = scorer.score(response, _extra(_candidate()), {})

    assert result.scores["score"] == 1.0
    assert result.extra_info["guide"] == "以下为部分商品参考："
    assert result.extra_info["pass"] is True


def test_low_fluency_fails() -> None:
    scorer = _make()
    judge = _judge(fluency=45)

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n以下商品：\n[MCP_1]",
            _extra(_candidate()),
            {},
        )

    assert result.scores["score"] == 0.0
    assert "fluency=45" in result.extra_info["reason"]


def test_low_relevance_fails() -> None:
    scorer = _make()
    judge = _judge(relevance=30)

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n以下商品：\n[MCP_1]",
            _extra(_candidate()),
            {},
        )

    assert result.scores["score"] == 0.0
    assert "relevance=30" in result.extra_info["reason"]


def test_repeat_fails() -> None:
    scorer = _make()
    judge = _judge(repeat=1)

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n以下商品：\n[MCP_1]",
            _extra(_candidate()),
            {},
        )

    assert result.scores["score"] == 0.0
    assert "repeat=1" in result.extra_info["reason"]


def test_prompt_receives_query_guide_marker_and_candidate_content() -> None:
    scorer = _make()
    judge = _judge()
    captured = {}

    def fake_call(prompt, **kwargs):
        captured["prompt"] = prompt
        return judge, json.dumps(judge)

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        side_effect=fake_call,
    ):
        scorer.score(
            "正文。\n以下商品：\n[MCP_1]",
            _extra(_candidate()),
            {},
        )

    prompt = captured["prompt"]
    assert "秦池特曲52度价格表" in prompt
    assert "以下商品：" in prompt
    assert "[MCP_1]" in prompt
    assert "品牌: 秦池" in prompt


def test_explicit_brand_guide_rejects_mixed_brand_items() -> None:
    scorer = _make(component_brand_guard=True)
    judge = _judge(relevance=95)
    candidate = _candidate(
        "第1件商品\n品牌: 汉鼎\n"
        "第2件商品\n品牌: 汉鼎\n"
        "第3件商品\n品牌: 野钓\n"
    )

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n汉鼎热门鱼竿参考：\n[MCP_1]",
            _extra(candidate),
            {},
        )

    assert result.scores["score"] == 0.0
    assert result.extra_info["component_brand_pass"] is False
    assert "野钓" in result.extra_info["component_brand_reason"]


def test_brand_mentioned_only_as_an_example_does_not_limit_open_recommendation() -> None:
    scorer = _make(component_brand_guard=True)
    judge = _judge(relevance=95)
    candidate = _candidate(
        "第1件商品\n品牌: 北大仓\n"
        "第2件商品\n品牌: 茅台\n"
        "第3件商品\n品牌: 郎酒\n"
    )

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n口粮酒例如北大仓。以下是酱酒价格示例：\n[MCP_1]",
            _extra(candidate),
            {},
        )

    assert result.scores["score"] == 1.0
    assert result.extra_info["component_brand_pass"] is True


def test_generic_brand_word_does_not_turn_no_brand_into_a_required_brand() -> None:
    scorer = _make(component_brand_guard=True)
    judge = _judge(relevance=92)
    candidate = _candidate(
        "第1件商品\n品牌: 无品牌\n"
        "第2件商品\n品牌: 罗蒙\n"
    )

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n优先选择注重传统工艺的品牌，以下是市场选项：\n[MCP_1]",
            _extra(candidate),
            {},
        )

    assert result.scores["score"] == 1.0
    assert result.extra_info["component_brand_pass"] is True


def test_category_prefix_overlap_is_not_an_explicit_brand_limit() -> None:
    scorer = _make(component_brand_guard=True)
    judge = _judge(relevance=92)
    candidate = _candidate(
        "第1件商品\n品牌: 武夷赞\n"
        "第2件商品\n品牌: 天乔\n"
        "第3件商品\n品牌: 极边\n"
    )

    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(judge, json.dumps(judge)),
    ):
        result = scorer.score(
            "正文。\n高端武夷岩茶很多，以下是高山茶产品示例：\n[MCP_1]",
            _extra(candidate),
            {},
        )

    assert result.scores["score"] == 1.0
    assert result.extra_info["component_brand_pass"] is True


def test_adjacent_repeat_ratio_compares_guide_with_line_before_it() -> None:
    response = (
        "下面这些是近期能搜到的商品示例，价格和库存会随时变。\n"
        "下面这些是近期能搜到的款，价格、库存随时会变：\n"
        "[MCP_1]"
    )

    assert _online_adjacent_repeat_ratio(
        "下面这些是近期能搜到的款，价格、库存随时会变：",
        response,
        "[MCP_1]",
    ) >= 0.45


def test_unparseable_llm_result_is_reported_as_evaluation_error() -> None:
    scorer = _make()
    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        return_value=(None, "not json"),
    ):
        result = scorer.score(
            "正文。\n以下商品：\n[MCP_1]",
            _extra(_candidate()),
            {},
        )

    assert result.scores["score"] == 0.0
    assert "_error" in result.extra_info


def test_unparseable_first_result_retries_once_then_passes() -> None:
    scorer = _make()
    judge = _judge()
    with patch.object(
        OnlineMCPSubjectiveScorer,
        "call_llm_with_deadline",
        side_effect=[
            (None, "truncated json"),
            (judge, json.dumps(judge)),
        ],
    ) as call:
        result = scorer.score(
            "正文。\n以下商品：\n[MCP_1]",
            _extra(_candidate()),
            {},
        )

    assert call.call_count == 2
    assert result.scores["score"] == 1.0
