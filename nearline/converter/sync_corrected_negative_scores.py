"""将修正标注表中的纠正打分同步回原始负例工作簿。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet

KEY_COLUMNS = ("SessionID", "序号")
ORIGINAL_SCORE_COLUMN = "最终分数"
CORRECTED_SCORE_COLUMN = "纠正打分"


@dataclass(frozen=True)
class SyncResult:
    total_rows: int
    updated_to_one: int
    preserved_zero: int
    output_path: Path


def _headers(worksheet: Worksheet) -> dict[str, int]:
    headers: dict[str, int] = {}
    for column_index, cell in enumerate(worksheet[1], start=1):
        if cell.value is not None:
            headers[str(cell.value).strip()] = column_index
    return headers


def _require_columns(worksheet: Worksheet, required: tuple[str, ...], table_name: str) -> dict[str, int]:
    headers = _headers(worksheet)
    missing = [column for column in required if column not in headers]
    if missing:
        raise ValueError(f"{table_name}缺少必要列: {', '.join(missing)}")
    return headers


def _normalize_key_part(value: Any) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError("匹配键不能为空")
    text = str(value).strip()
    try:
        number = Decimal(text)
    except InvalidOperation:
        return text
    if number == number.to_integral_value():
        return str(number.to_integral_value())
    return format(number.normalize(), "f")


def _row_key(worksheet: Worksheet, row: int, headers: dict[str, int]) -> tuple[str, str]:
    return tuple(
        _normalize_key_part(worksheet.cell(row, headers[column]).value)
        for column in KEY_COLUMNS
    )  # type: ignore[return-value]


def _parse_score(value: Any, key: tuple[str, str]) -> int:
    try:
        score = Decimal(str(value).strip())
    except (InvalidOperation, AttributeError):
        score = Decimal("NaN")
    if score not in (Decimal(0), Decimal(1)):
        raise ValueError(f"纠正打分只能为 0 或 1，记录 {key} 的值为 {value!r}")
    return int(score)


def _index_rows(
    worksheet: Worksheet,
    headers: dict[str, int],
    table_name: str,
) -> dict[tuple[str, str], int]:
    index: dict[tuple[str, str], int] = {}
    for row in range(2, worksheet.max_row + 1):
        key = _row_key(worksheet, row, headers)
        if key in index:
            raise ValueError(f"{table_name}存在重复匹配键: {key}")
        index[key] = row
    return index


def sync_corrected_scores(
    original_path: str | Path,
    corrected_path: str | Path,
    output_path: str | Path,
) -> SyncResult:
    original_path = Path(original_path)
    corrected_path = Path(corrected_path)
    output_path = Path(output_path)

    original_workbook = load_workbook(original_path, data_only=False)
    corrected_workbook = load_workbook(corrected_path, data_only=True)
    original_sheet = original_workbook.active
    corrected_sheet = corrected_workbook.active
    original_headers = _require_columns(
        original_sheet,
        KEY_COLUMNS + (ORIGINAL_SCORE_COLUMN,),
        "原始表",
    )
    corrected_headers = _require_columns(
        corrected_sheet,
        KEY_COLUMNS + (CORRECTED_SCORE_COLUMN,),
        "修正表",
    )
    original_rows = _index_rows(original_sheet, original_headers, "原始表")
    corrected_rows = _index_rows(corrected_sheet, corrected_headers, "修正表")

    unmatched = sorted(set(corrected_rows) - set(original_rows))
    if unmatched:
        preview = ", ".join(map(str, unmatched[:5]))
        raise ValueError(f"修正表存在原始表中未匹配的记录: {preview}")

    scores: dict[tuple[str, str], int] = {}
    for key, row in corrected_rows.items():
        value = corrected_sheet.cell(row, corrected_headers[CORRECTED_SCORE_COLUMN]).value
        scores[key] = _parse_score(value, key)

    updated_to_one = 0
    preserved_zero = 0
    for key, score in scores.items():
        if score == 1:
            row = original_rows[key]
            score_cell = original_sheet.cell(row, original_headers[ORIGINAL_SCORE_COLUMN])
            if score_cell.value != 1:
                updated_to_one += 1
            score_cell.value = 1
        else:
            preserved_zero += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    original_workbook.save(output_path)
    return SyncResult(
        total_rows=len(scores),
        updated_to_one=updated_to_one,
        preserved_zero=preserved_zero,
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="原始标注 Excel")
    parser.add_argument("corrected", type=Path, help="修正标注 Excel")
    parser.add_argument("output", type=Path, help="同步后的输出 Excel")
    args = parser.parse_args()
    result = sync_corrected_scores(args.original, args.corrected, args.output)
    print(
        f"同步完成: 总记录={result.total_rows}, 改为1={result.updated_to_one}, "
        f"保留0={result.preserved_zero}, 输出={result.output_path}"
    )


if __name__ == "__main__":
    main()
