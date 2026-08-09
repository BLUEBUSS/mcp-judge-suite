"""Convert the Qwen/Lite human-evaluation workbook to judge-ready Parquet.

Human-score mapping for this evaluation set:
  0 / 1 -> neg (unusable)
  2 / 3 -> pos (usable)

The source workbook contains one shared input and two candidate responses per
row.  This converter writes Qwen-only, Lite-only, and combined evaluation
files using the project's five-field Parquet contract.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq

from converter.xlsx_to_parquet import (
    _build_sample,
    normalize_mcp_data,
)


DEFAULT_XLSX = "qwen+lite 100条.xlsx"
DEFAULT_SHEET = "Sheet1"

SHARED_HEADERS = {
    "qid": "qid",
    "logid": "logid",
    "current_time": "当前时间",
    "query": "query",
    "aladdin": "阿拉丁(初步解答)",
    "reference": "模型参考(搜索结果)",
    "mcp_data": "MCP(智能组件)",
    "latent_intent": "后验需求",
}

MODEL_HEADERS = {
    "qwen": {
        "response": "qwen模型回复",
        "score": "qwen评分",
        "remark": "qwen备注",
    },
    "lite": {
        "response": "lite模型回复",
        "score": "lite评分",
        "remark": "lite备注",
    },
}


def human_label(score: int) -> str:
    """Map the confirmed four-level human score to the binary judge label."""
    if score not in (0, 1, 2, 3):
        raise ValueError(f"人工评分必须是 0/1/2/3，实际为 {score!r}")
    return "pos" if score >= 2 else "neg"


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _score(value: Any, *, row_number: int, header: str) -> int:
    if value is None or value == "":
        raise ValueError(f"第 {row_number} 行 {header} 为空")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"第 {row_number} 行 {header} 不是数字: {value!r}") from exc
    if not parsed.is_integer():
        raise ValueError(f"第 {row_number} 行 {header} 不是整数: {value!r}")
    result = int(parsed)
    human_label(result)
    return result


def _build_prompt(row: dict[str, Any]) -> str:
    """Reconstruct the full business prompt from the shared workbook fields."""
    return "\n".join([
        f"<搜索结果>{_text(row['reference'])}</搜索结果>",
        f"<智能组件>{_text(row['mcp_data'])}</智能组件>",
        f"当前时间：{_text(row['current_time'])}",
        f"<问题>{_text(row['query'])}</问题>",
        f"<初步解答>{_text(row['aladdin'])}</初步解答>",
        f"<后验需求>{_text(row['latent_intent'])}</后验需求>",
    ])


def _header_indexes(header_row: tuple[Any, ...]) -> dict[str, int]:
    indexes: dict[str, int] = {}
    for index, value in enumerate(header_row):
        if value is not None:
            indexes[str(value).strip()] = index
    required = set(SHARED_HEADERS.values())
    for fields in MODEL_HEADERS.values():
        required.update(fields.values())
    missing = sorted(required - set(indexes))
    if missing:
        raise ValueError(f"工作表缺少必需列: {missing}")
    return indexes


def build_eval_samples(
    xlsx_path: str | os.PathLike[str],
    *,
    sheet_name: str = DEFAULT_SHEET,
) -> dict[str, list[dict[str, Any]]]:
    """Read the merged sheet and return judge samples grouped by model."""
    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    if sheet_name not in workbook.sheetnames:
        raise ValueError(
            f"工作簿不存在 sheet={sheet_name!r}，可用 sheets={workbook.sheetnames}"
        )
    sheet = workbook[sheet_name]
    rows = sheet.iter_rows(values_only=True)
    try:
        header_row = next(rows)
    except StopIteration as exc:
        raise ValueError("工作表为空") from exc
    indexes = _header_indexes(header_row)

    grouped: dict[str, list[dict[str, Any]]] = {"qwen": [], "lite": []}
    for row_number, values in enumerate(rows, start=2):
        if not any(value not in (None, "") for value in values):
            continue
        shared = {
            key: values[indexes[header]]
            for key, header in SHARED_HEADERS.items()
        }
        query = _text(shared["query"]).strip()
        if not query:
            raise ValueError(f"第 {row_number} 行 query 为空")
        mcp_data = normalize_mcp_data(_text(shared["mcp_data"]))
        shared["mcp_data"] = mcp_data
        prompt_content = _build_prompt(shared)

        for model_name, model_headers in MODEL_HEADERS.items():
            response = _text(values[indexes[model_headers["response"]]])
            if not response.strip():
                raise ValueError(
                    f"第 {row_number} 行 {model_headers['response']} 为空"
                )
            score = _score(
                values[indexes[model_headers["score"]]],
                row_number=row_number,
                header=model_headers["score"],
            )
            remark = _text(values[indexes[model_headers["remark"]]])
            sample = _build_sample(
                user_query=query,
                prompt_content=prompt_content,
                response=response,
                reference=_text(shared["reference"]),
                mcp_data=mcp_data,
                label=human_label(score),
                split=f"{model_name}_eval",
                current_time=_text(shared["current_time"]) or None,
                aladdin=_text(shared["aladdin"]),
                latent_intent=_text(shared["latent_intent"]),
            )
            sample["extra_info"].update({
                "source_model": model_name,
                "human_score": str(score),
                "human_remark": remark,
                "source_row": str(row_number),
                "qid": _text(shared["qid"]),
                "logid": _text(shared["logid"]),
            })
            grouped[model_name].append(sample)

    if not grouped["qwen"] or len(grouped["qwen"]) != len(grouped["lite"]):
        raise ValueError(
            "Qwen/Lite 样本数量为空或不一致: "
            f"qwen={len(grouped['qwen'])}, lite={len(grouped['lite'])}"
        )
    return grouped


def write_eval_parquets(
    grouped: dict[str, list[dict[str, Any]]],
    out_dir: str | os.PathLike[str],
) -> dict[str, Path]:
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "qwen": output_dir / "qwen_100_eval.parquet",
        "lite": output_dir / "lite_100_eval.parquet",
        "combined": output_dir / "qwen_lite_200_eval.parquet",
    }
    for name, samples in (
        ("qwen", grouped["qwen"]),
        ("lite", grouped["lite"]),
        ("combined", grouped["qwen"] + grouped["lite"]),
    ):
        table = pa.Table.from_pylist(samples, schema=_evaluation_schema())
        pq.write_table(table, outputs[name])
        print(f"[write] {outputs[name]} rows={len(samples)}")
    return outputs


def _evaluation_schema() -> pa.Schema:
    """Return an explicit Arrow schema matching the project's v1 contract.

    An explicit schema is required because pandas 3 infers large_string and
    preserves Python dict field order, while the delivery contract requires
    string plus fixed nested struct ordering.
    """
    reward_entry = pa.struct([
        pa.field("kwargs", pa.struct([pa.field("_placeholder", pa.string())])),
        pa.field("weight", pa.float64()),
    ])
    rewards = pa.struct([
        pa.field("mcp_component_format", reward_entry),
        pa.field("mcp_subjective", reward_entry),
    ])
    extra_info = pa.struct([
        pa.field("user_query", pa.string()),
        pa.field("current_time", pa.string()),
        pa.field("current_date", pa.string()),
        pa.field("reference", pa.string()),
        pa.field("aladdin", pa.string()),
        pa.field("latent_intent", pa.string()),
        pa.field("mcp_data", pa.string()),
        pa.field("ground_truth", pa.string()),
        pa.field("label", pa.string()),
        pa.field("split", pa.string()),
        pa.field("rewards", rewards),
        pa.field("source_model", pa.string()),
        pa.field("human_score", pa.string()),
        pa.field("human_remark", pa.string()),
        pa.field("source_row", pa.string()),
        pa.field("qid", pa.string()),
        pa.field("logid", pa.string()),
    ])
    return pa.schema([
        pa.field("data_source", pa.string()),
        pa.field("prompt", pa.list_(pa.struct([
            pa.field("content", pa.string()),
            pa.field("role", pa.string()),
        ]))),
        pa.field("response", pa.string()),
        pa.field("reward_model", pa.struct([
            pa.field("_placeholder", pa.string()),
        ])),
        pa.field("extra_info", extra_info),
    ])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--sheet", default=DEFAULT_SHEET)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    grouped = build_eval_samples(args.xlsx, sheet_name=args.sheet)
    outputs = write_eval_parquets(grouped, args.out_dir)
    for model_name in ("qwen", "lite"):
        samples = grouped[model_name]
        labels = [sample["extra_info"]["label"] for sample in samples]
        print(
            f"[{model_name}] rows={len(samples)} "
            f"pos={labels.count('pos')} neg={labels.count('neg')}"
        )
    print(f"[combined] rows={len(grouped['qwen']) + len(grouped['lite'])}")
    for name, path in outputs.items():
        print(f"[{name}] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
