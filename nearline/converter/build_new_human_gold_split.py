"""Freeze the four chronological GSB human-gold batches for Judge iteration.

The fixed Qwen response is treated as a stability control after its first
appearance. Only responses not seen in earlier batches enter validation or
black-box accuracy denominators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

from converter.xlsx_to_parquet import _build_sample, normalize_mcp_data


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "精标数据"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "new_human_gold_v2"

BATCHES = [
    {
        "dataset_group": "GSB-0718",
        "file_name": "0718MCP-GSB100组_全量数据.xlsx",
        "sheet_name": "全量数据",
        "score_header": "初标打分",
        "reason_header": "初标原因",
        "error_header": "初标错误类型",
    },
    {
        "dataset_group": "GSB-0721晚",
        "file_name": "0721晚MCP-GSB100组_平台_标注数据.xlsx",
        "sheet_name": "标注数据",
        "score_header": "打分",
        "reason_header": "原因",
        "error_header": "错误类型",
    },
    {
        "dataset_group": "GSB-0722",
        "file_name": "0722MCP-GSB100组_平台_标注数据 (1).xlsx",
        "sheet_name": "标注数据",
        "score_header": "打分",
        "reason_header": "原因",
        "error_header": "错误类型",
    },
    {
        "dataset_group": "GSB-0722晚",
        "file_name": "0722晚MCP-GSB75组_平台_标注数据.xlsx",
        "sheet_name": "标注数据",
        "score_header": "打分",
        "reason_header": "原因",
        "error_header": "错误类型",
    },
]


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _fingerprint(query: str, response: str) -> str:
    return hashlib.sha256(f"{query}\u241f{response}".encode("utf-8")).hexdigest()


def _binary_label(value: Any, *, source: str, row_number: int) -> tuple[int, str]:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} 第{row_number}行人工分数无效: {value!r}") from exc
    if numeric not in (0.0, 1.0):
        raise ValueError(f"{source} 第{row_number}行人工分数不是0/1: {value!r}")
    score = int(numeric)
    return score, "pos" if score == 1 else "neg"


def _extract_mcp_data(rag_info: str) -> str:
    match = re.search(r"智能组件\s*[：:]\s*", rag_info or "")
    if not match:
        return ""
    value = (rag_info or "")[match.end():]
    value = re.split(r"\n\s*RAG(?:\s|$)", value, maxsplit=1)[0].strip()
    return normalize_mcp_data(value)


def _read_batch(input_dir: Path, spec: dict[str, str]) -> list[dict[str, Any]]:
    path = input_dir / spec["file_name"]
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[spec["sheet_name"]]
    iterator = sheet.iter_rows(values_only=True)
    headers = [_text(value) for value in next(iterator)]
    indexes = {header: index for index, header in enumerate(headers) if header}
    required = {
        "序号",
        "问题",
        "模型名称",
        "回复",
        "RAG信息",
        spec["score_header"],
    }
    missing = sorted(required - indexes.keys())
    if missing:
        raise ValueError(f"{path.name}/{sheet.title} 缺少列: {missing}")

    rows = []
    for excel_row, values in enumerate(iterator, start=2):
        query = _text(values[indexes["问题"]])
        response = _text(values[indexes["回复"]])
        if not query and not response:
            continue
        if not query or not response:
            raise ValueError(f"{path.name} 第{excel_row}行问题或回复为空")
        score, label = _binary_label(
            values[indexes[spec["score_header"]]],
            source=path.name,
            row_number=excel_row,
        )
        mcp_data = _extract_mcp_data(_text(values[indexes["RAG信息"]]))
        if not mcp_data:
            raise ValueError(f"{path.name} 第{excel_row}行未解析出候选MCP")
        rows.append(
            {
                "dataset_group": spec["dataset_group"],
                "source_file": path.name,
                "source_sheet": sheet.title,
                "excel_row": excel_row,
                "source_id": _text(values[indexes["序号"]]),
                "query": query,
                "response": response,
                "model": _text(values[indexes["模型名称"]]),
                "human_score": score,
                "human_label": label,
                "human_reason": (
                    _text(values[indexes[spec["reason_header"]]])
                    if spec["reason_header"] in indexes
                    else ""
                ),
                "human_error_type": (
                    _text(values[indexes[spec["error_header"]]])
                    if spec["error_header"] in indexes
                    else ""
                ),
                "mcp_data": mcp_data,
                "fingerprint": _fingerprint(query, response),
            }
        )
    return rows


def validate_duplicate_labels(rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["fingerprint"]].append(row)
    conflicts = [
        occurrences
        for occurrences in grouped.values()
        if len({row["human_label"] for row in occurrences}) > 1
    ]
    if conflicts:
        first = conflicts[0]
        locations = ", ".join(
            f"{row['source_file']}#{row['excel_row']}={row['human_label']}"
            for row in first
        )
        raise ValueError(f"相同Query+Response存在人工标签冲突: {locations}")


def build_frozen_split(input_dir: Path = DEFAULT_INPUT_DIR) -> dict[str, list[dict[str, Any]]]:
    batches = [_read_batch(input_dir, spec) for spec in BATCHES]
    all_rows = [row for batch in batches for row in batch]
    validate_duplicate_labels(all_rows)

    seen: set[str] = set()
    novel_by_batch: list[list[dict[str, Any]]] = []
    stability_controls: list[dict[str, Any]] = []
    for batch in batches:
        novel = []
        for row in batch:
            if row["fingerprint"] in seen:
                stability_controls.append(row)
            else:
                novel.append(row)
        novel_by_batch.append(novel)
        seen.update(row["fingerprint"] for row in batch)

    return {
        "dev_train": novel_by_batch[0],
        "dev_validation": novel_by_batch[1],
        "blackbox_0722": novel_by_batch[2],
        "blackbox_0722_late": novel_by_batch[3],
        "blackbox_combined": novel_by_batch[2] + novel_by_batch[3],
        "stability_controls": stability_controls,
    }


def _to_sample(row: dict[str, Any], split_name: str) -> dict[str, Any]:
    sample = _build_sample(
        user_query=row["query"],
        prompt_content=row["query"],
        response=row["response"],
        reference="",
        mcp_data=row["mcp_data"],
        label=row["human_label"],
        split=split_name,
    )
    sample["extra_info"].update(
        {
            "fingerprint": row["fingerprint"],
            "dataset_group": row["dataset_group"],
            "source_file": row["source_file"],
            "source_sheet": row["source_sheet"],
            "excel_row": str(row["excel_row"]),
            "source_id": row["source_id"],
            "source_model": row["model"],
            "human_score": str(row["human_score"]),
            "human_reason": row["human_reason"],
            "human_error_type": row["human_error_type"],
        }
    )
    return sample


def write_frozen_artifacts(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    split = build_frozen_split(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for split_name, rows in split.items():
        parquet_path = output_dir / f"{split_name}.parquet"
        manifest_path = output_dir / f"{split_name}_manifest.json"
        samples = [_to_sample(row, split_name) for row in rows]
        pd.DataFrame(samples).to_parquet(parquet_path, index=False, engine="pyarrow")
        manifest_path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        outputs[f"{split_name}_parquet"] = parquet_path
        outputs[f"{split_name}_manifest"] = manifest_path

    summary = {
        name: {
            "rows": len(rows),
            "pos": sum(row["human_label"] == "pos" for row in rows),
            "neg": sum(row["human_label"] == "neg" for row in rows),
        }
        for name, rows in split.items()
    }
    summary_path = output_dir / "split_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    outputs["summary"] = summary_path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    outputs = write_frozen_artifacts(args.input_dir, args.output_dir)
    for name, path in outputs.items():
        print(f"[write] {name}: {path}")


if __name__ == "__main__":
    main()
