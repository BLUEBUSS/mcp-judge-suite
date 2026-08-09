from __future__ import annotations

from pathlib import Path

import openpyxl

from converter.qwen_lite_xlsx_to_parquet import (
    build_eval_samples,
    human_label,
    write_eval_parquets,
)
from converter.schema_contract import validate_delivery_file


HEADERS = [
    "qid",
    "logid",
    "log_date",
    "当前时间",
    "query",
    "阿拉丁(初步解答)",
    "模型参考(搜索结果)",
    "MCP(智能组件)",
    "后验需求",
    "qwen模型回复",
    "lite模型回复",
    "qwen评分",
    "qwen备注",
    "lite评分",
    "lite备注",
]


def _write_fixture(path: Path) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"
    sheet.append(HEADERS)
    sheet.append([
        "q1",
        "l1",
        "2026-07-14",
        "现在是2026年07月14日星期二。",
        "问题一",
        "初步解答一",
        "参考一",
        '{"component_name":"mcp_a","component_content":"card"}',
        "需求一",
        "### 标题\n正文\n<guide>引导</guide><component_name>mcp_a</component_name>",
        "Lite 无挂载",
        2,
        "Qwen 可用",
        0,
        "Lite 不可用",
    ])
    sheet.append([
        "q2",
        "l2",
        "2026-07-14",
        "现在是2026年07月14日星期二。",
        "问题二",
        None,
        "参考二",
        '{"component_name":"mcp_b","component_content":"card"}',
        None,
        "Qwen 无挂载",
        "### 标题\n正文\n<guide>引导</guide><component_name>mcp_b</component_name>",
        1,
        "Qwen 不可用",
        3,
        "Lite 可用",
    ])
    workbook.save(path)


def test_human_label_mapping() -> None:
    assert [human_label(score) for score in range(4)] == ["neg", "neg", "pos", "pos"]


def test_builds_model_specific_samples_and_valid_parquets(tmp_path: Path) -> None:
    source = tmp_path / "eval.xlsx"
    _write_fixture(source)

    grouped = build_eval_samples(source)

    assert len(grouped["qwen"]) == 2
    assert len(grouped["lite"]) == 2
    assert [row["extra_info"]["label"] for row in grouped["qwen"]] == ["pos", "neg"]
    assert [row["extra_info"]["label"] for row in grouped["lite"]] == ["neg", "pos"]
    assert grouped["qwen"][0]["extra_info"]["human_score"] == "2"
    assert grouped["lite"][1]["extra_info"]["source_model"] == "lite"
    assert "<问题>问题一</问题>" in grouped["qwen"][0]["prompt"][0]["content"]

    outputs = write_eval_parquets(grouped, tmp_path / "data")
    assert all(path.exists() for path in outputs.values())
    assert validate_delivery_file(outputs["qwen"]) == []
    assert validate_delivery_file(outputs["lite"]) == []
    assert validate_delivery_file(outputs["combined"]) == []
