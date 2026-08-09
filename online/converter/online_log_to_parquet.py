"""将在线场景 JSONL 转为 MCP Judge Parquet。

在线日志的顶层字段为 ``query/prompt/response``。候选卡片位于 Prompt
的 ``### MCP信息`` 段落，回复使用 ``[MCP_n]`` 标记挂载卡片。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

DATA_SOURCE = "mcp_eval_online"
CURRENT_TIME_TEXT = "现在是2026年07月27日。"

_HEADING_RE = re.compile(r"(?m)^###[ \t]+([^\r\n]+?)[ \t]*$")
_CANDIDATE_START_RE = re.compile(
    r"(?mi)^\[(MCP[-_]\d+)\]\s*标题\s*[：:]\s*(.*?)\s*$"
)
_SOURCE_RE = re.compile(r"来源于\s*([A-Za-z0-9_.-]+)", re.I)
_DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")


def _canonical_id(value: str) -> str:
    """将兼容输入 ``MCP-1`` 统一为正式编号 ``MCP_1``。"""
    number = re.search(r"\d+", value)
    return f"MCP_{number.group(0)}" if number else value.upper()


def _markdown_sections(content: str) -> dict[str, list[str]]:
    matches = list(_HEADING_RE.finditer(content or ""))
    sections: dict[str, list[str]] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        name = match.group(1).strip()
        sections.setdefault(name, []).append(content[start:end].strip())
    return sections


def _last_nonempty(values: list[str] | None) -> str:
    for value in reversed(values or []):
        if value.strip():
            return value.strip()
    return ""


def _parse_candidates(section: str) -> list[dict[str, str]]:
    matches = list(_CANDIDATE_START_RE.finditer(section or ""))
    candidates: list[dict[str, str]] = []
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(section)
        )
        content = section[body_start:body_end].strip()
        source_match = _SOURCE_RE.search(content)
        candidates.append(
            {
                "id": _canonical_id(match.group(1)),
                "title": match.group(2).strip(),
                "source": source_match.group(1) if source_match else "",
                "content": content,
            }
        )
    return candidates


def parse_online_prompt(content: str) -> dict[str, Any]:
    """解析在线 Markdown Prompt，返回 Judge 使用的标准字段。"""
    content = str(content or "")
    sections = _markdown_sections(content)
    user_query = _last_nonempty(sections.get("用户问题"))
    background = "\n".join(sections.get("背景信息", []))
    date_match = _DATE_RE.search(background or content)
    if date_match:
        year, month, day = date_match.groups()
        current_time = f"现在是{year}年{int(month):02d}月{int(day):02d}日。"
    else:
        current_time = CURRENT_TIME_TEXT

    mcp_section = _last_nonempty(sections.get("MCP信息"))
    candidates = _parse_candidates(mcp_section)
    return {
        "reference": _last_nonempty(sections.get("公开资料")),
        "mcp_data": json.dumps(candidates, ensure_ascii=False),
        "mcp_candidates": candidates,
        "candidate_ids": [item["id"] for item in candidates],
        "current_time": current_time,
        "user_query": user_query,
        "aladdin": "",
        "latent_intent": "",
    }


def default_rewards() -> dict[str, dict[str, Any]]:
    return {
        "online_mcp_format": {
            "weight": 1.0,
            "kwargs": {"_placeholder": ""},
        },
        "online_mcp_subjective": {
            "weight": 1.0,
            "kwargs": {"_placeholder": ""},
        },
    }


def _load_rows(log_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    path = Path(log_path)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_number} 行不是合法 JSON: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")
            rows.append(row)
    return rows


def build_samples(log_path: str | Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for line_number, row in enumerate(_load_rows(log_path), start=1):
        for field in ("query", "prompt", "response"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{log_path} 第 {line_number} 行的 {field} "
                    "必须是非空字符串"
                )
        prompt = row["prompt"]
        response = row["response"]
        query = row["query"].strip()
        parsed = parse_online_prompt(prompt)
        prompt_user_query = parsed["user_query"]
        parse_warnings: list[str] = []
        if prompt_user_query and prompt_user_query.strip() != query:
            parse_warnings.append("query_mismatch")
        info = {
            "user_query": query,
            "prompt_user_query": prompt_user_query,
            "parse_warnings": parse_warnings,
            "current_time": parsed["current_time"],
            "current_date": parsed["current_time"],
            "reference": parsed["reference"],
            "aladdin": "",
            "latent_intent": "",
            "mcp_data": parsed["mcp_data"],
            "mcp_candidates": parsed["mcp_candidates"],
            "candidate_ids": parsed["candidate_ids"],
            "ground_truth": "",
            "label": "unknown",
            "split": "eval",
            "source_index": line_number,
            "rewards": default_rewards(),
        }
        samples.append(
            {
                "data_source": DATA_SOURCE,
                "prompt": [{"role": "user", "content": prompt or str(query)}],
                "response": response,
                "reward_model": {"_placeholder": ""},
                "extra_info": info,
            }
        )
    return samples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = build_samples(args.log)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(samples).to_parquet(output, index=False, engine="pyarrow")
    candidate_rows = sum(
        bool(sample["extra_info"]["candidate_ids"]) for sample in samples
    )
    print(f"[write] {output} rows={len(samples)}")
    print(f"[online-mcp] 有候选={candidate_rows} 无候选={len(samples)-candidate_rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
