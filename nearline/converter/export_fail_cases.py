"""导出评测中判定不通过的样本 (供人工复核).

分两类:
  1. tune_fail/  —— tune 里 label=pos 但被判 fail 的正例误伤
  2. neg_missed/ —— eval_final 里 label=neg 但被判 pass 的负例漏抓

每条样本导出成一个 md 文件, 含:
  - 用户请求 / 当前时间 / 参考信息 / MCP 信息
  - 模型回复 (可读格式)
  - 人工原始标注理由 (若有)
  - LLM 判定结果 (每规则 pass/reason)

用法:
  python converter/export_fail_cases.py \\
      --tune-report reports/m8_vote_tune.json \\
      --neg-report reports/m8_vote_neg.json \\
      --out-dir fail_cases/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _render_case(idx: int, row: pd.Series, judge: dict[str, Any],
                 case_type: str) -> str:
    """把一条样本渲染成 md 字符串."""
    ei = row["extra_info"]
    lines: list[str] = []
    lines.append(f"# {case_type} · idx={idx}")
    lines.append("")

    # 判定摘要
    lines.append("## 判定摘要")
    lines.append(f"- **case_type**: {case_type}")
    lines.append(f"- **total_score**: {judge.get('total')}")
    extras = judge.get("extras", {}) or {}
    lines.append("")

    # LLM 主观判定
    lines.append("## LLM 主观判定")
    for k in ("mcp_subjective",):
        v = extras.get(k) or {}
        lines.append(f"### {k}")
        lines.append(f"- pass: {v.get('pass')}")
        reason = v.get("reason")
        if isinstance(reason, str) and reason:
            lines.append(f"- reason: {reason}")
        judge_raw = v.get("judge_raw")
        if judge_raw:
            lines.append("- judge_raw:")
            lines.append("```json")
            lines.append(str(judge_raw))
            lines.append("```")
        lines.append("")

    # 输入信息
    lines.append("## 用户请求")
    lines.append("```")
    lines.append(str(ei.get("user_query", "")))
    lines.append("```")
    lines.append("")
    lines.append(f"**当前时间**: {ei.get('current_time', '')}")
    lines.append("")

    ref = str(ei.get("reference", ""))
    if ref.strip():
        lines.append("## 参考信息 (reference)")
        lines.append("```")
        lines.append(ref[:3000] + ("..." if len(ref) > 3000 else ""))
        lines.append("```")
        lines.append("")

    mcp = str(ei.get("mcp_data", ""))
    if mcp.strip():
        lines.append("## MCP 信息 (mcp_data)")
        lines.append("```json")
        lines.append(mcp[:3000] + ("..." if len(mcp) > 3000 else ""))
        lines.append("```")
        lines.append("")

    lines.append("## 模型回复 (response)")
    lines.append("```")
    lines.append(str(row["response"]))
    lines.append("```")
    lines.append("")

    if case_type == "neg_missed":
        neg_meta = ei.get("neg_meta") or {}
        if neg_meta:
            lines.append("## 人工原始标注 (neg_meta)")
            lines.append(f"- **final_score**: {neg_meta.get('final_score')}")
            lines.append(
                f"- **final_error_type**: {neg_meta.get('final_error_type')}"
            )
            lines.append(f"- **final_reason**: {neg_meta.get('final_reason')}")
            lines.append(f"- **final_hint**: {neg_meta.get('final_hint')}")
            lines.append("")

    return "\n".join(lines)


def _dump_cases(
    df: pd.DataFrame,
    report_rows: list[dict],
    out_dir: str,
    case_type: str,
    keep_predicate,
) -> int:
    """把满足 keep_predicate 的样本导出到 out_dir/idx_<n>.md."""
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for r in report_rows:
        idx = r["idx"]
        if not keep_predicate(r):
            continue
        if idx >= len(df):
            continue
        row = df.iloc[idx]
        md = _render_case(idx, row, r, case_type)
        with open(os.path.join(out_dir, f"idx_{idx:04d}.md"),
                  "w", encoding="utf-8") as f:
            f.write(md)
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tune-report",
        default=os.path.join(_ROOT, "reports/m8_vote_tune.json"),
    )
    parser.add_argument(
        "--neg-report",
        default=os.path.join(_ROOT, "reports/m8_vote_neg.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(_ROOT, "fail_cases"),
    )
    args = parser.parse_args()

    # tune fail (pos 被误判为 fail)
    tune_df = pd.read_parquet(os.path.join(_ROOT, "data/train_val.parquet"))
    tune_df = tune_df[
        tune_df["extra_info"].apply(lambda x: x.get("split") == "tune")
    ].reset_index(drop=True)

    with open(args.tune_report, "r", encoding="utf-8") as f:
        tune_rows = json.load(f)

    tune_fail_dir = os.path.join(args.out_dir, "tune_fail")
    tune_fail = _dump_cases(
        tune_df, tune_rows, tune_fail_dir, "tune_fail",
        keep_predicate=lambda r: r["total"] < 0.99,
    )
    print(f"[tune_fail] wrote {tune_fail} cases → {tune_fail_dir}")

    # neg missed (neg 被误判为 pass)
    eval_df = pd.read_parquet(os.path.join(_ROOT, "data/eval_final.parquet"))
    neg_df = eval_df[
        eval_df["extra_info"].apply(lambda x: x.get("label") == "neg")
    ].reset_index(drop=True)

    with open(args.neg_report, "r", encoding="utf-8") as f:
        neg_rows = json.load(f)

    neg_miss_dir = os.path.join(args.out_dir, "neg_missed")
    neg_miss = _dump_cases(
        neg_df, neg_rows, neg_miss_dir, "neg_missed",
        keep_predicate=lambda r: r["total"] >= 0.99,
    )
    print(f"[neg_missed] wrote {neg_miss} cases → {neg_miss_dir}")

    # 写一个 README 索引
    idx_path = os.path.join(args.out_dir, "README.md")
    with open(idx_path, "w", encoding="utf-8") as f:
        f.write(f"""# 判定不通过样本导出

**生成时间**: 见 git log
**来源报告**:
- tune: `{os.path.relpath(args.tune_report, _ROOT)}`
- neg:  `{os.path.relpath(args.neg_report, _ROOT)}`

## 目录

- `tune_fail/` — {tune_fail} 条 tune 正例被 LLM 判定为 fail (误伤)
  用于分析 LLM 是否过严, 或数据是否本身有问题.
- `neg_missed/` — {neg_miss} 条 eval 负例被 LLM 判定为 pass (漏抓)
  用于分析 LLM 是否过松, 或标注是否有争议.

每个 md 文件对应一个样本 (`idx_XXXX.md`), 含:
1. LLM 逐规则判定 + 置信度
2. 用户请求 / 参考信息 / MCP 信息 / 模型回复
3. neg_missed 附人工原始标注理由 (若有)

## 使用建议

- 优先审 `tune_fail/` 中 confidence 高的 (LLM 很确定但判错)
- 优先审 `neg_missed/` 中 human final_error_type='组件与内容不匹配' 的
""")
    print(f"[index] {idx_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
