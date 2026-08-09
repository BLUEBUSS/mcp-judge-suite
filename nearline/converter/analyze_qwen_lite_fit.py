"""Analyze binary agreement between human labels and MCP Judge results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _metrics(records: list[dict[str, Any]], pass_key: str = "judge_pass") -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for record in records:
        human_pass = record["human_pass"]
        predicted_pass = record[pass_key]
        if human_pass and predicted_pass:
            tp += 1
        elif not human_pass and predicted_pass:
            fp += 1
        elif human_pass and not predicted_pass:
            fn += 1
        else:
            tn += 1
    total = tp + fp + fn + tn
    correct = tp + tn
    precision = _ratio(tp, tp + fp)
    recall_pos = _ratio(tp, tp + fn)
    recall_neg = _ratio(tn, tn + fp)
    return {
        "n": total,
        "human_pos": tp + fn,
        "human_neg": tn + fp,
        "judge_pos": tp + fp,
        "judge_neg": tn + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "correct": correct,
        "accuracy": _ratio(correct, total),
        "accuracy_ci95": _wilson(correct, total),
        "precision": precision,
        "recall_pos": recall_pos,
        "recall_neg": recall_neg,
        "balanced_accuracy": (recall_pos + recall_neg) / 2,
        "f1": _ratio(2 * precision * recall_pos, precision + recall_pos),
    }


def _load_records(parquet_path: Path, details_path: Path) -> list[dict[str, Any]]:
    dataframe = pd.read_parquet(parquet_path)
    details = json.loads(details_path.read_text(encoding="utf-8"))
    if len(dataframe) != len(details):
        raise ValueError(f"Parquet/明细数量不一致: {len(dataframe)} != {len(details)}")

    records: list[dict[str, Any]] = []
    for index, row in dataframe.iterrows():
        detail = details[index]
        if int(detail["idx"]) != index:
            raise ValueError(f"明细 idx 错位: row={index}, detail={detail['idx']}")
        info = dict(row["extra_info"])
        format_score = float(detail["details"]["mcp_component_format"]["score"])
        subjective_score = float(detail["details"]["mcp_subjective"]["score"])
        format_extra = detail["extras"]["mcp_component_format"]
        subjective_extra = detail["extras"]["mcp_subjective"]
        human_pass = info["label"] == "pos"
        judge_pass = float(detail["total"]) >= 1.0 - 1e-9
        if judge_pass != (format_score >= 1.0 and subjective_score >= 1.0):
            raise ValueError(f"聚合结果与 scorer 明细不一致: idx={index}")
        records.append({
            "idx": index,
            "model": info["source_model"],
            "split": info["split"],
            "source_row": info["source_row"],
            "qid": info["qid"],
            "logid": info["logid"],
            "query": info["user_query"],
            "human_score": int(info["human_score"]),
            "human_remark": info["human_remark"],
            "human_pass": human_pass,
            "judge_pass": judge_pass,
            "format_pass": format_score >= 1.0,
            "subjective_pass": subjective_score >= 1.0,
            "format_category": format_extra.get("primary_cat", ""),
            "format_issues": "; ".join(format_extra.get("all_issues", [])),
            "fluency_score": subjective_extra.get("fluency_score"),
            "relevance_score": subjective_extra.get("relevance_score"),
            "repeat_count": subjective_extra.get("repeat_count"),
            "repeat_overlap": subjective_extra.get("repeat_overlap"),
            "subjective_reason": subjective_extra.get("reason", ""),
        })
    return records


def _misclassification_cause(record: dict[str, Any]) -> str:
    if record["human_pass"] and not record["judge_pass"]:
        if not record["format_pass"] and not record["subjective_pass"]:
            return "FN: format+subjective"
        if not record["format_pass"]:
            return "FN: format_only"
        return "FN: subjective_only"
    if not record["human_pass"] and record["judge_pass"]:
        return "FP: both_passed"
    return "correct"


def _score_breakdown(records: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for score in range(4):
        selected = [record for record in records if record["human_score"] == score]
        judge_passes = sum(record["judge_pass"] for record in selected)
        agreements = sum(record["human_pass"] == record["judge_pass"] for record in selected)
        output[str(score)] = {
            "n": len(selected),
            "judge_pass": judge_passes,
            "judge_pass_rate": _ratio(judge_passes, len(selected)),
            "agreement": agreements,
            "agreement_rate": _ratio(agreements, len(selected)),
        }
    return output


def build_analysis(records: list[dict[str, Any]]) -> dict[str, Any]:
    scopes = {
        "overall": records,
        "qwen": [record for record in records if record["model"] == "qwen"],
        "lite": [record for record in records if record["model"] == "lite"],
    }
    analysis: dict[str, Any] = {
        "label_mapping": {"0": "neg", "1": "neg", "2": "pos", "3": "pos"},
        "scopes": {},
    }
    for name, selected in scopes.items():
        misclassified = [
            record for record in selected
            if record["human_pass"] != record["judge_pass"]
        ]
        analysis["scopes"][name] = {
            "combined_judge": _metrics(selected),
            "format_only_counterfactual": _metrics(selected, "format_pass"),
            "subjective_only_counterfactual": _metrics(selected, "subjective_pass"),
            "human_score_breakdown": _score_breakdown(selected),
            "misclassification_causes": dict(Counter(
                _misclassification_cause(record) for record in misclassified
            )),
            "format_categories": dict(Counter(
                record["format_category"] for record in selected
            )),
            "misclassified": len(misclassified),
        }
    return analysis


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _metrics_table(analysis: dict[str, Any]) -> list[str]:
    lines = [
        "| 范围 | N | 人工通过/不通过 | Judge通过/不通过 | TP | FP | FN | TN | 拟合率 | 95% CI | 正例召回 | 负例召回 | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"overall": "总体", "qwen": "Qwen", "lite": "Lite"}
    for key in ("overall", "qwen", "lite"):
        metrics = analysis["scopes"][key]["combined_judge"]
        ci = metrics["accuracy_ci95"]
        lines.append(
            f"| {names[key]} | {metrics['n']} | {metrics['human_pos']}/{metrics['human_neg']} "
            f"| {metrics['judge_pos']}/{metrics['judge_neg']} | {metrics['tp']} | {metrics['fp']} "
            f"| {metrics['fn']} | {metrics['tn']} | {_pct(metrics['accuracy'])} "
            f"| {_pct(ci[0])}–{_pct(ci[1])} | {_pct(metrics['recall_pos'])} "
            f"| {_pct(metrics['recall_neg'])} | {_pct(metrics['f1'])} |"
        )
    return lines


def _counterfactual_table(analysis: dict[str, Any]) -> list[str]:
    lines = [
        "| 范围 | 当前双 Scorer | 仅格式 Scorer | 仅主观 Scorer |",
        "|---|---:|---:|---:|",
    ]
    names = {"overall": "总体", "qwen": "Qwen", "lite": "Lite"}
    for key in ("overall", "qwen", "lite"):
        scope = analysis["scopes"][key]
        lines.append(
            f"| {names[key]} | {_pct(scope['combined_judge']['accuracy'])} "
            f"| {_pct(scope['format_only_counterfactual']['accuracy'])} "
            f"| {_pct(scope['subjective_only_counterfactual']['accuracy'])} |"
        )
    return lines


def write_markdown(analysis: dict[str, Any], records: list[dict[str, Any]], path: Path) -> None:
    overall = analysis["scopes"]["overall"]
    causes = overall["misclassification_causes"]
    lines = [
        "# Qwen + Lite 100 条 MCP Judge 2.0 拟合评测",
        "",
        "## 口径",
        "",
        "- 人工分 0/1 = 不通过（neg），2/3 = 通过（pos）。",
        "- Judge total=1 = 通过，total=0 = 不通过。",
        "- 拟合率 = (TP + TN) / N。",
        "",
        "## 核心结果",
        "",
        *_metrics_table(analysis),
        "",
        "## 不一致原因",
        "",
        f"- 人工通过但 Judge 拒绝（FN）：{overall['combined_judge']['fn']} 条。",
        f"- 人工不通过但 Judge 放行（FP）：{overall['combined_judge']['fp']} 条。",
        f"- FN 仅由格式 Scorer 导致：{causes.get('FN: format_only', 0)} 条。",
        f"- FN 仅由主观 Scorer 导致：{causes.get('FN: subjective_only', 0)} 条。",
        f"- FN 同时被两个 Scorer 拒绝：{causes.get('FN: format+subjective', 0)} 条。",
        "",
        "## Scorer 贡献对照（反事实）",
        "",
        "以下仅复用本次两个 scorer 的已有输出，不代表改动后的最终线上效果。",
        "",
        *_counterfactual_table(analysis),
        "",
        "## 按人工四档分数观察 Judge 通过率",
        "",
        "| 模型 | 人工分 | N | Judge 通过 | Judge 通过率 | 与二分类人工一致率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in ("qwen", "lite"):
        breakdown = analysis["scopes"][model]["human_score_breakdown"]
        for score in range(4):
            item = breakdown[str(score)]
            lines.append(
                f"| {model.upper()} | {score} | {item['n']} | {item['judge_pass']} "
                f"| {_pct(item['judge_pass_rate'])} | {_pct(item['agreement_rate'])} |"
            )

    lines.extend([
        "",
        "## 误判明细",
        "",
        "| idx | 模型 | Excel行 | query | 人工分 | 人工备注 | 人工 | Judge | 归因 | 格式分类 | fluency | relevance | repeat |",
        "|---:|---|---:|---|---:|---|---|---|---|---|---:|---:|---:|",
    ])
    for record in records:
        cause = _misclassification_cause(record)
        if cause == "correct":
            continue
        query = str(record["query"]).replace("|", "\\|").replace("\n", " ")
        remark = str(record["human_remark"] or "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {record['idx']} | {record['model']} | {record['source_row']} | {query} "
            f"| {record['human_score']} | {remark} "
            f"| {'通过' if record['human_pass'] else '不通过'} "
            f"| {'通过' if record['judge_pass'] else '不通过'} | {cause} "
            f"| {record['format_category']} | {record['fluency_score']} "
            f"| {record['relevance_score']} | {record['repeat_count']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_misclassified_csv(records: list[dict[str, Any]], path: Path) -> None:
    selected = []
    for record in records:
        cause = _misclassification_cause(record)
        if cause == "correct":
            continue
        selected.append({**record, "cause": cause})
    fields = [
        "idx", "model", "source_row", "qid", "logid", "query", "human_score",
        "human_remark", "human_pass", "judge_pass", "cause", "format_pass",
        "subjective_pass", "format_category", "format_issues", "fluency_score",
        "relevance_score", "repeat_count", "repeat_overlap", "subjective_reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--details", required=True, type=Path)
    parser.add_argument("--out-prefix", required=True, type=Path)
    args = parser.parse_args()

    records = _load_records(args.parquet, args.details)
    analysis = build_analysis(records)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out_prefix.with_suffix(".json")
    markdown_path = args.out_prefix.with_suffix(".md")
    csv_path = args.out_prefix.parent / f"{args.out_prefix.name}_misclassified.csv"
    json_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(analysis, records, markdown_path)
    write_misclassified_csv(records, csv_path)
    print(f"[write] {markdown_path}")
    print(f"[write] {json_path}")
    print(f"[write] {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
