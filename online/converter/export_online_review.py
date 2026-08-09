"""合并在线 Parquet 与 Runner 明细，生成可审计的复核数据 JSON。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _scorer_score(detail: dict[str, Any], name: str) -> float:
    try:
        return float(detail.get("details", {}).get(name, {}).get("score", 0))
    except (TypeError, ValueError):
        return 0.0


def build_review_payload(
    frame: pd.DataFrame,
    details: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(frame) != len(details):
        raise ValueError(
            f"Parquet 与 Judge 明细行数不一致: {len(frame)} != {len(details)}"
        )

    all_rows: list[dict[str, Any]] = []
    for position, detail in enumerate(details):
        detail_index = int(detail.get("idx", position))
        if detail_index != position:
            raise ValueError(
                f"Judge 明细顺序异常: 位置 {position} 的 idx={detail_index}"
            )
        source = frame.iloc[position]
        extra = _plain(dict(source["extra_info"]))
        scorer_extras = detail.get("extras", {}) or {}
        format_extra = scorer_extras.get("online_mcp_format", {}) or {}
        subjective_extra = (
            scorer_extras.get("online_mcp_subjective", {}) or {}
        )
        format_score = _scorer_score(detail, "online_mcp_format")
        subjective_score = _scorer_score(
            detail, "online_mcp_subjective"
        )
        evaluation_error = str(
            subjective_extra.get("_error")
            or format_extra.get("_error")
            or ""
        )
        total = float(detail.get("total", 0))
        if evaluation_error:
            failure_stage = "评测错误"
        elif format_score < 1:
            failure_stage = "格式"
        elif subjective_score < 1:
            failure_stage = "主观质量"
        else:
            failure_stage = "通过"

        format_issues = format_extra.get("blocking_issues", []) or []
        candidates = _plain(extra.get("mcp_candidates", []))
        row = {
            "source_row": position + 1,
            "query": str(extra.get("user_query", "")),
            "machine_result": "通过" if total >= 1 - 1e-9 else "不通过",
            "failure_stage": failure_stage,
            "primary_issue": (
                evaluation_error
                or (
                    str(format_extra.get("primary_cat", ""))
                    if format_score < 1
                    else str(subjective_extra.get("reason", ""))
                )
            ),
            "format_issues": "；".join(str(item) for item in format_issues),
            "guide": str(subjective_extra.get("guide", "")),
            "fluency_score": subjective_extra.get("fluency_score"),
            "relevance_score": subjective_extra.get("relevance_score"),
            "repeat_count": subjective_extra.get("repeat_count"),
            "judge_reason": str(subjective_extra.get("reason", "")),
            "fluency_reason": str(
                subjective_extra.get("fluency_reason", "")
            ),
            "relevance_reason": str(
                subjective_extra.get("relevance_reason", "")
            ),
            "item_check_reason": str(
                subjective_extra.get(
                    "component_item_checks_reason", ""
                )
            ),
            "evaluation_error": evaluation_error,
            "response": str(source["response"]),
            "mcp_candidates": json.dumps(
                candidates,
                ensure_ascii=False,
                indent=2,
            ),
            "human_result": "",
            "human_issue_type": "",
            "human_comment": "",
        }
        all_rows.append(row)

    issue_rows = [
        row for row in all_rows if row["machine_result"] == "不通过"
    ]
    summary = {
        "total": len(all_rows),
        "passed": sum(row["machine_result"] == "通过" for row in all_rows),
        "failed": len(issue_rows),
        "evaluation_errors": sum(
            bool(row["evaluation_error"]) for row in all_rows
        ),
        "format_failed": sum(
            row["failure_stage"] == "格式" for row in all_rows
        ),
        "subjective_failed": sum(
            row["failure_stage"] == "主观质量" for row in all_rows
        ),
    }
    return {
        "summary": summary,
        "issue_rows": issue_rows,
        "all_rows": all_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--details", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    frame = pd.read_parquet(args.parquet)
    details = json.loads(Path(args.details).read_text(encoding="utf-8"))
    payload = build_review_payload(frame, details)
    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[write] {output}")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
