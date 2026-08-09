from __future__ import annotations

import json
from pathlib import Path

import pytest

from converter.online_log_to_parquet import (
    DATA_SOURCE,
    build_samples,
    parse_online_prompt,
)


def _prompt_with_mcp() -> str:
    return """### 回答要求
请回答问题。

### 用户问题
秦池特曲52度价格表

### 背景信息
当前时间：2026年07月03日 星期五 16时

### MCP信息
[MCP_1] 标题：秦池特曲52度价格
参考特征：发布于2026-07-03 Friday 16:00，来源于mcp-server-youxuan
摘要：第1件商品
商品标题: 秦池特曲V3 52度 500mL 6瓶
品牌: 秦池特曲
价格: 168元

### 公开资料
[1] 标题：秦池白酒
摘要：秦池特曲相关信息。
"""


def test_parse_online_prompt_extracts_markdown_sections_and_candidate() -> None:
    parsed = parse_online_prompt(_prompt_with_mcp())

    assert parsed["user_query"] == "秦池特曲52度价格表"
    assert parsed["current_time"] == "现在是2026年07月03日。"
    assert parsed["reference"].startswith("[1] 标题：秦池白酒")
    assert parsed["candidate_ids"] == ["MCP_1"]
    assert parsed["mcp_candidates"] == [
        {
            "id": "MCP_1",
            "title": "秦池特曲52度价格",
            "source": "mcp-server-youxuan",
            "content": (
                "参考特征：发布于2026-07-03 Friday 16:00，"
                "来源于mcp-server-youxuan\n"
                "摘要：第1件商品\n"
                "商品标题: 秦池特曲V3 52度 500mL 6瓶\n"
                "品牌: 秦池特曲\n"
                "价格: 168元"
            ),
        }
    ]


def test_parse_online_prompt_without_mcp_returns_empty_candidates() -> None:
    parsed = parse_online_prompt(
        """### 用户问题
橙色芭比玫瑰的花语和寓意

### 背景信息
当前时间：2026年07月03日 星期五 16时

### 公开资料
[1] 玫瑰资料
"""
    )

    assert parsed["user_query"] == "橙色芭比玫瑰的花语和寓意"
    assert parsed["candidate_ids"] == []
    assert parsed["mcp_candidates"] == []
    assert parsed["mcp_data"] == "[]"


def test_mcp_information_instructions_are_not_mistaken_for_real_candidates() -> None:
    parsed = parse_online_prompt(
        """### MCP信息说明
回答可以插入[MCP_xxx]，例如[MCP_1]。

### 用户问题
普通问题

### 公开资料
普通资料
"""
    )

    assert parsed["candidate_ids"] == []


def test_top_level_query_is_authoritative_when_prompt_copy_conflicts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "query_conflict.jsonl"
    path.write_text(
        json.dumps(
            {
                "query": "顶层真实问题",
                "prompt": "### 用户问题\nPrompt里的旧问题",
                "response": "回答",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sample = build_samples(path)[0]

    assert sample["extra_info"]["user_query"] == "顶层真实问题"
    assert sample["extra_info"]["prompt_user_query"] == "Prompt里的旧问题"
    assert "query_mismatch" in sample["extra_info"]["parse_warnings"]


def test_build_samples_preserves_all_rows_and_online_reward_names(
    tmp_path: Path,
) -> None:
    path = tmp_path / "input.jsonl"
    rows = [
        {
            "query": "秦池特曲52度价格表",
            "prompt": _prompt_with_mcp(),
            "response": "以下是在售商品参考：\n[MCP_1]",
        },
        {
            "query": "无卡片问题",
            "prompt": "### 用户问题\n无卡片问题",
            "response": "普通回答",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )

    samples = build_samples(path)

    assert len(samples) == 2
    assert all(sample["data_source"] == DATA_SOURCE for sample in samples)
    assert samples[0]["extra_info"]["candidate_ids"] == ["MCP_1"]
    assert samples[1]["extra_info"]["candidate_ids"] == []
    assert set(samples[0]["extra_info"]["rewards"]) == {
        "online_mcp_format",
        "online_mcp_subjective",
    }


def test_build_samples_rejects_bad_json_instead_of_silently_dropping_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"query":"ok","prompt":"","response":""}\n{bad json}\n')

    with pytest.raises(ValueError, match=r"第 2 行"):
        build_samples(path)


@pytest.mark.parametrize("field", ["query", "prompt", "response"])
def test_build_samples_rejects_missing_or_empty_required_fields(
    tmp_path: Path,
    field: str,
) -> None:
    row = {"query": "q", "prompt": "p", "response": "r"}
    row[field] = ""
    path = tmp_path / f"empty_{field}.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        build_samples(path)


@pytest.mark.skipif(
    not (
        Path(__file__).parents[2]
        / "商品q-summary-lite-res0724-v20-step_60-aglin.jsonl"
    ).exists(),
    reason="本地真实在线样本不存在",
)
def test_real_262_file_has_expected_candidate_distribution() -> None:
    path = (
        Path(__file__).parents[2]
        / "商品q-summary-lite-res0724-v20-step_60-aglin.jsonl"
    )

    samples = build_samples(path)

    assert len(samples) == 262
    with_candidates = sum(
        bool(sample["extra_info"]["candidate_ids"]) for sample in samples
    )
    assert with_candidates == 100
    assert len(samples) - with_candidates == 162
