from __future__ import annotations

import numpy as np

from reward.scores.score_online_mcp_format import (
    CAT_DUPLICATE,
    CAT_GUIDE_MISSING,
    CAT_MISSING,
    CAT_OK,
    CAT_UNEXPECTED,
    CAT_UNKNOWN,
    OnlineMCPFormatScorer,
    classify_online,
    extract_online_mounts,
)


def test_extracts_standalone_marker_and_previous_line_as_guide() -> None:
    response = "秦池特曲价格因规格不同而变化。\n\n以下是部分在售商品参考：  \n[MCP_1]"

    mounts = extract_online_mounts(response)

    assert mounts == [
        {
            "id": "MCP_1",
            "raw": "[MCP_1]",
            "guide": "以下是部分在售商品参考：",
            "standalone": True,
            "occurrence": 1,
        }
    ]


def test_matching_candidate_and_marker_passes() -> None:
    primary, issues, mounts = classify_online(
        "正文。\n以下是相关商品：\n[MCP_1]",
        candidate_ids=["MCP_1"],
    )

    assert primary == CAT_OK
    assert issues == [CAT_OK]
    assert mounts[0]["guide"] == "以下是相关商品："


def test_candidate_without_marker_is_missing_and_fails() -> None:
    scorer = OnlineMCPFormatScorer(params={})

    result = scorer.score(
        "只有正文，没有卡片",
        {"candidate_ids": ["MCP_1"]},
        {},
    )

    assert result.scores["score"] == 0.0
    assert CAT_MISSING in result.extra_info["blocking_issues"]


def test_no_candidate_and_no_marker_passes() -> None:
    scorer = OnlineMCPFormatScorer(params={})

    result = scorer.score("普通回答", {"candidate_ids": []}, {})

    assert result.scores["score"] == 1.0
    assert result.extra_info["primary_cat"] == CAT_OK


def test_marker_without_candidate_is_unexpected() -> None:
    primary, issues, _ = classify_online(
        "下面是商品：\n[MCP_1]",
        candidate_ids=[],
    )

    assert primary == CAT_UNEXPECTED
    assert CAT_UNEXPECTED in issues


def test_unknown_candidate_number_fails() -> None:
    primary, issues, _ = classify_online(
        "下面是商品：\n[MCP_2]",
        candidate_ids=["MCP_1"],
    )

    assert primary == CAT_UNKNOWN
    assert CAT_UNKNOWN in issues
    assert CAT_MISSING in issues


def test_duplicate_marker_fails() -> None:
    primary, issues, mounts = classify_online(
        "第一处：\n[MCP_1]\n\n第二处：\n[MCP_1]",
        candidate_ids=["MCP_1"],
    )

    assert primary == CAT_DUPLICATE
    assert CAT_DUPLICATE in issues
    assert [mount["occurrence"] for mount in mounts] == [1, 2]


def test_inline_marker_after_citation_has_no_guide_and_fails() -> None:
    primary, issues, mounts = classify_online(
        "这款产品适合日常使用。[15][MCP_1]",
        candidate_ids=["MCP_1"],
    )

    assert primary == CAT_GUIDE_MISSING
    assert CAT_GUIDE_MISSING in issues
    assert mounts[0]["guide"] == ""
    assert mounts[0]["standalone"] is False


def test_inline_marker_with_explicit_downstream_cue_has_a_guide() -> None:
    primary, issues, mounts = classify_online(
        "部分商品信息（如下方衣柜类推荐）与卧室门无关。[MCP_1]",
        candidate_ids=["MCP_1"],
    )

    assert primary == CAT_OK
    assert issues == [CAT_OK]
    assert "如下方衣柜类推荐" in mounts[0]["guide"]


def test_inline_marker_can_extract_guide_clause_from_long_line() -> None:
    primary, issues, mounts = classify_online(
        "前面是正文。[3][4] 购买时注意渠道。"
        "以下是一些市场参考信息：[MCP_1]",
        candidate_ids=["MCP_1"],
    )

    assert primary == CAT_OK
    assert issues == [CAT_OK]
    assert mounts[0]["guide"] == "以下是一些市场参考信息："


def test_marker_inside_fenced_code_is_not_a_real_mount() -> None:
    primary, issues, mounts = classify_online(
        "示例：\n```\n[MCP_1]\n```",
        candidate_ids=["MCP_1"],
    )

    assert mounts == []
    assert primary == CAT_MISSING
    assert CAT_MISSING in issues


def test_empty_numpy_candidate_ids_from_parquet_are_supported() -> None:
    scorer = OnlineMCPFormatScorer(params={})

    result = scorer.score(
        "普通回答",
        {"candidate_ids": np.array([], dtype=object)},
        {},
    )

    assert result.scores["score"] == 1.0
