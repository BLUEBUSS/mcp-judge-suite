from __future__ import annotations

from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from converter.sync_corrected_negative_scores import sync_corrected_scores


ORIGINAL_HEADERS = [
    "SessionID",
    "序号",
    "问题",
    "最终分数",
    "最终错误类型",
    "最终原因",
]
CORRECTED_HEADERS = ["SessionID", "序号", "问题", "纠正打分"]


def _write_workbook(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "工作表1"
    worksheet.append(headers)
    for row in rows:
        worksheet.append(row)
    workbook.save(path)


def test_sync_updates_score_one_and_preserves_zero_labels(tmp_path: Path) -> None:
    original = tmp_path / "original.xlsx"
    corrected = tmp_path / "corrected.xlsx"
    output = tmp_path / "output.xlsx"
    _write_workbook(
        original,
        ORIGINAL_HEADERS,
        [
            [1001, 1, "改为正例", 0, "事实错误", "原始原因一"],
            [1002, 2, "仍为负例", 0, "组件错误", "原始原因二"],
        ],
    )
    _write_workbook(
        corrected,
        CORRECTED_HEADERS,
        [
            ["1001.0", "1", "改为正例", 1],
            ["1002", "2.0", "仍为负例", 0],
        ],
    )

    result = sync_corrected_scores(original, corrected, output)

    worksheet = load_workbook(output, data_only=False).active
    assert worksheet.cell(2, 4).value == 1
    assert worksheet.cell(2, 5).value == "事实错误"
    assert worksheet.cell(2, 6).value == "原始原因一"
    assert worksheet.cell(3, 4).value == 0
    assert worksheet.cell(3, 5).value == "组件错误"
    assert worksheet.cell(3, 6).value == "原始原因二"
    assert result.total_rows == 2
    assert result.updated_to_one == 1
    assert result.preserved_zero == 1


def test_sync_rejects_unmatched_corrected_rows(tmp_path: Path) -> None:
    original = tmp_path / "original.xlsx"
    corrected = tmp_path / "corrected.xlsx"
    output = tmp_path / "output.xlsx"
    _write_workbook(original, ORIGINAL_HEADERS, [[1001, 1, "问题", 0, "错误", "原因"]])
    _write_workbook(corrected, CORRECTED_HEADERS, [[9999, 1, "不存在", 1]])

    with pytest.raises(ValueError, match="修正表存在原始表中未匹配的记录"):
        sync_corrected_scores(original, corrected, output)

    assert not output.exists()


def test_sync_rejects_duplicate_keys(tmp_path: Path) -> None:
    original = tmp_path / "original.xlsx"
    corrected = tmp_path / "corrected.xlsx"
    output = tmp_path / "output.xlsx"
    _write_workbook(original, ORIGINAL_HEADERS, [[1001, 1, "问题", 0, "错误", "原因"]])
    _write_workbook(
        corrected,
        CORRECTED_HEADERS,
        [[1001, 1, "问题", 0], ["1001.0", "1.0", "重复问题", 1]],
    )

    with pytest.raises(ValueError, match="修正表存在重复匹配键"):
        sync_corrected_scores(original, corrected, output)


def test_sync_rejects_invalid_score(tmp_path: Path) -> None:
    original = tmp_path / "original.xlsx"
    corrected = tmp_path / "corrected.xlsx"
    output = tmp_path / "output.xlsx"
    _write_workbook(original, ORIGINAL_HEADERS, [[1001, 1, "问题", 0, "错误", "原因"]])
    _write_workbook(corrected, CORRECTED_HEADERS, [[1001, 1, "问题", "待确认"]])

    with pytest.raises(ValueError, match="纠正打分只能为 0 或 1"):
        sync_corrected_scores(original, corrected, output)
