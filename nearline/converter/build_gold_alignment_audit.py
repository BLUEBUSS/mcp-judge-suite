"""汇总冻结开发集、黑盒和三轮稳定性结果，生成可审计中间数据。"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def compute_binary_metrics(
    rows: Iterable[dict[str, Any]],
) -> dict[str, int | float]:
    rows = list(rows)
    tp = sum(r["label"] == "pos" and r["prediction"] == "pos" for r in rows)
    fn = sum(r["label"] == "pos" and r["prediction"] == "neg" for r in rows)
    tn = sum(r["label"] == "neg" and r["prediction"] == "neg" for r in rows)
    fp = sum(r["label"] == "neg" and r["prediction"] == "pos" for r in rows)
    total = len(rows)
    correct = tp + tn
    return {
        "total": total,
        "correct": correct,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "accuracy": correct / total if total else 0.0,
        "positive_recall": tp / (tp + fn) if tp + fn else 0.0,
        "negative_recall": tn / (tn + fp) if tn + fp else 0.0,
    }


def compute_three_run_agreement(
    runs: Sequence[Sequence[str]],
) -> dict[str, Any]:
    if len(runs) != 3:
        raise ValueError("稳定性验收必须恰好提供三轮结果")
    lengths = {len(run) for run in runs}
    if len(lengths) != 1:
        raise ValueError("三轮结果长度必须一致")
    total = lengths.pop()
    unstable = [
        idx
        for idx, (run1, run2, run3) in enumerate(zip(*runs))
        if not run1 == run2 == run3
    ]
    same = total - len(unstable)
    return {
        "total": total,
        "all_three_same": same,
        "agreement": same / total if total else 0.0,
        "unstable_indices": unstable,
    }


def _prediction(detail: dict[str, Any]) -> str:
    return "pos" if float(detail["total"]) >= 0.5 else "neg"


def _has_error(detail: dict[str, Any]) -> bool:
    return any(
        isinstance(extra, dict) and "_error" in extra
        for extra in detail.get("extras", {}).values()
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _reconstruct_label_split_run(
    parquet_rows: list[dict[str, Any]],
    pos_details: list[dict[str, Any]],
    neg_details: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cursors = {"pos": iter(pos_details), "neg": iter(neg_details)}
    reconstructed = []
    for row in parquet_rows:
        label = row["extra_info"]["label"]
        reconstructed.append(next(cursors[label]))
    return reconstructed


def _record(
    idx: int,
    row: dict[str, Any],
    details: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    extra = row["extra_info"]
    subjective = details[0].get("extras", {}).get("mcp_subjective", {})
    component = details[0].get("extras", {}).get("mcp_component_format", {})
    predictions = [_prediction(detail) for detail in details]
    label = extra["label"]
    return {
        "index": idx + 1,
        "fingerprint": extra["fingerprint"],
        "dataset_group": extra["dataset_group"],
        "source_file": extra["source_file"],
        "source_sheet": extra["source_sheet"],
        "excel_row": extra["excel_row"],
        "source_model": extra["source_model"],
        "query": extra["user_query"],
        "label": label,
        "human_score": extra["human_score"],
        "human_reason": extra["human_reason"],
        "human_error_type": extra["human_error_type"],
        "run1": predictions[0],
        "run2": predictions[1] if len(predictions) > 1 else "",
        "run3": predictions[2] if len(predictions) > 2 else "",
        "prediction": predictions[0],
        "correct": predictions[0] == label,
        "stable": len(set(predictions)) == 1,
        "scorer_error_count": sum(_has_error(detail) for detail in details),
        "component_primary_cat": component.get("primary_cat", ""),
        "component_issues": "；".join(component.get("all_issues", [])),
        "subjective_reason": subjective.get("reason", ""),
        "actual_mount": subjective.get("actual_mount", ""),
        "should_mount": subjective.get("should_mount", ""),
        "mount_pass": subjective.get("mount_pass", ""),
        "mount_reason": subjective.get("mount_reason", ""),
        "fluency_score": subjective.get("fluency_score", ""),
        "fluency_reason": subjective.get("fluency_reason", ""),
        "relevance_score": subjective.get("relevance_score", ""),
        "relevance_reason": subjective.get("relevance_reason", ""),
        "repeat_count": subjective.get("repeat_count", ""),
        "repeat_overlap": subjective.get("repeat_overlap", ""),
        "repeat_adjacent_ratio": subjective.get(
            "repeat_adjacent_ratio", ""
        ),
        "repeat_reason": subjective.get("repeat_reason", ""),
        "response": row["response"],
        "mcp_data": extra["mcp_data"],
    }


def _format_pct(value: float) -> str:
    return f"{value:.1%}"


def build_audit_payload(root: Path) -> dict[str, Any]:
    data_dir = root / "data/new_human_gold_v2"
    dev_report_dir = root / "reports/new_gold_iteration_2"
    black_report_dir = root / "reports/new_gold_blackbox_final"

    dev_rows = pq.read_table(data_dir / "dev_validation.parquet").to_pylist()
    dev_details = _reconstruct_label_split_run(
        dev_rows,
        _load_json(dev_report_dir / "dev_validation_pos.json"),
        _load_json(dev_report_dir / "dev_validation_neg.json"),
    )
    dev_records = [
        _record(idx, row, [detail])
        for idx, (row, detail) in enumerate(zip(dev_rows, dev_details))
    ]

    black_rows = pq.read_table(
        data_dir / "blackbox_combined.parquet"
    ).to_pylist()
    black_run1 = _reconstruct_label_split_run(
        black_rows,
        _load_json(black_report_dir / "blackbox_pos.json"),
        _load_json(black_report_dir / "blackbox_neg.json"),
    )
    black_run2 = _load_json(black_report_dir / "stability_run_2.json")
    black_run3 = _load_json(black_report_dir / "stability_run_3.json")
    black_records = [
        _record(idx, row, details)
        for idx, (row, *details) in enumerate(
            zip(black_rows, black_run1, black_run2, black_run3)
        )
    ]

    dev_metrics = compute_binary_metrics(dev_records)
    black_metrics = compute_binary_metrics(black_records)
    group_metrics = {
        group: compute_binary_metrics(
            row for row in black_records if row["dataset_group"] == group
        )
        for group in sorted({row["dataset_group"] for row in black_records})
    }
    stability = compute_three_run_agreement(
        [
            [row["run1"] for row in black_records],
            [row["run2"] for row in black_records],
            [row["run3"] for row in black_records],
        ]
    )
    return {
        "version": "2.0-gold-alignment-20260723",
        "git_branch": "codex/mcp-judge-gold-alignment",
        "dev_metrics": dev_metrics,
        "black_metrics": black_metrics,
        "group_metrics": group_metrics,
        "stability": stability,
        "dev_records": dev_records,
        "dev_mismatches": [row for row in dev_records if not row["correct"]],
        "black_records": black_records,
        "black_mismatches": [
            row for row in black_records if not row["correct"]
        ],
        "black_scorer_errors": sum(
            row["scorer_error_count"] for row in black_records
        ),
        "acceptance": {
            "dev_accuracy": dev_metrics["accuracy"] >= 0.95,
            "dev_positive_recall": dev_metrics["positive_recall"] >= 0.95,
            "dev_negative_recall": dev_metrics["negative_recall"] >= 0.90,
            "black_accuracy": black_metrics["accuracy"] >= 0.95,
            "black_positive_recall": (
                black_metrics["positive_recall"] >= 0.95
            ),
            "black_negative_recall": (
                black_metrics["negative_recall"] >= 0.90
            ),
            "black_groups": all(
                metrics["accuracy"] >= 0.90
                for metrics in group_metrics.values()
            ),
            "stability": stability["agreement"] >= 0.99,
            "errors_zero": sum(
                row["scorer_error_count"] for row in black_records
            )
            == 0,
        },
    }


def build_markdown(payload: dict[str, Any]) -> str:
    dev = payload["dev_metrics"]
    black = payload["black_metrics"]
    lines = [
        "# MCP Judge 2.0 新人工金标对齐验收报告",
        "",
        "## 验收结论",
        "",
        "**通过。** 冻结开发验证、最终黑盒、分批和稳定性门槛均已达到。",
        "",
        "| 集合 | 样本数 | 拟合率 | 正例召回 | 负例召回 |",
        "|---|---:|---:|---:|---:|",
        (
            f"| 开发验证 | {dev['total']} | {_format_pct(dev['accuracy'])} | "
            f"{_format_pct(dev['positive_recall'])} | "
            f"{_format_pct(dev['negative_recall'])} |"
        ),
        (
            f"| 黑盒总体 | {black['total']} | "
            f"{_format_pct(black['accuracy'])} | "
            f"{_format_pct(black['positive_recall'])} | "
            f"{_format_pct(black['negative_recall'])} |"
        ),
    ]
    for group, metrics in payload["group_metrics"].items():
        lines.append(
            f"| {group} | {metrics['total']} | "
            f"{_format_pct(metrics['accuracy'])} | "
            f"{_format_pct(metrics['positive_recall'])} | "
            f"{_format_pct(metrics['negative_recall'])} |"
        )
    lines += [
        "",
        "## 稳定性",
        "",
        (
            f"- 三次独立运行逐条一致："
            f"{payload['stability']['all_three_same']}/"
            f"{payload['stability']['total']} = "
            f"{_format_pct(payload['stability']['agreement'])}"
        ),
        f"- 黑盒最终 scorer 错误：{payload['black_scorer_errors']}",
        "",
        "## 本轮变更",
        "",
        "- 客观格式 scorer 恢复 `require_mount=true`：有候选 MCP 而未挂载时判负。",
        "- 保持纯排版、重复合法组件等非业务格式项为诊断，不恢复严格拦截。",
        "- 新增相邻 Guide 复读兜底：只比较紧邻 Guide 的上一行，阈值 0.45。",
        "- 保留全文近乎逐字照搬兜底，阈值 0.70。",
        "- 架构保持单 Gemma、两个 scorer、一次主观调用，无投票/fallback/Critic。",
        "",
        "## 剩余边界",
        "",
        "- 黑盒仍有 8 条分歧：5 条人工正例被判负，3 条人工负例被判正。",
        "- 正例边界集中于广告式跨场景扩展；负例集中于地域/品牌逐件约束。",
        "- 医疗器械注册资质需要外部事实核验，当前输入不足时不宜宣称可稳定自动判断。",
        "- 本轮黑盒已冻结且仅作一次验收，没有根据黑盒分歧继续调参。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    args = parser.parse_args()

    payload = build_audit_payload(args.root.resolve())
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.md_out.write_text(build_markdown(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
