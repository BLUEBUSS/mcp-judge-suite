"""Runner CLI: 读 parquet → 逐条按 rewards 编排分发到已注册 scorer → 聚合报表.

用法:
  python -m runner.cli score \\
    --parquet data/train_val.parquet \\
    --split tune \\
    --configs configs/score_mcp_component_format.yaml \\
    --report reports/tune_component_format.md

平台化: --configs 可传多个 yaml, runner 自动按 data_source_filter + extra_info.rewards
路由样本到对应 scorer, 新增维度只需追加 yaml, runner 零改动.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from reward import (  # noqa: E402
    ScoreResult,
    ScorerConfig,
    aggregate_scores,
    load_scorer_from_yaml,
)

# 强制注册: import 一次让 @register_scorer 装饰器落到 ScorerRegistry
import reward.scores.score_mcp_component_format  # noqa: F401, E402
import reward.scores.score_mcp_subjective  # noqa: F401, E402
import reward.scores.score_online_mcp_format  # noqa: F401, E402
import reward.scores.score_online_mcp_subjective  # noqa: F401, E402


def _load_env_file(path: str) -> None:
    """轻量 .env 加载 (KEY=VAL, 忽略注释与空行). 已存在的 env 不覆盖."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_env_file(os.path.join(_ROOT, ".env"))


PROMPTS_ROOT = os.path.join(_ROOT, "reward/prompts")
MAX_SCORE_WORKERS = 32


def normalize_workers(workers: int) -> int:
    """Validate and cap one scoring process at the service concurrency limit."""
    if workers <= 0:
        raise ValueError("workers 必须大于 0")
    return min(workers, MAX_SCORE_WORKERS)


def build_llm_overrides(url: str | None, key: str | None, model: str | None) -> dict[str, Any]:
    """Build explicit CLI overrides for generic and MCP judge connection keys."""
    overrides: dict[str, Any] = {}
    for value, generic_key, mcp_key in (
        (url, "url", "mcp_judge_url"),
        (key, "key", "mcp_judge_key"),
        (model, "model", "mcp_judge_model"),
    ):
        if value:
            overrides[generic_key] = value
            overrides[mcp_key] = value
    return overrides


def _is_subjective(inst: Any) -> bool:
    """主观打分器 = 依赖 LLM Prompt Judge (有 prompt_template); 客观 = 纯规则."""
    return hasattr(inst, "prompt_template")


def _load_scorers(config_paths: list[str], defaults: dict[str, Any] | None):
    out: list[tuple[ScorerConfig, Any]] = []
    for path in config_paths:
        cfg, inst = load_scorer_from_yaml(
            path, prompts_root=PROMPTS_ROOT, defaults=defaults,
        )
        out.append((cfg, inst))
        kind = "主观(LLM)" if _is_subjective(inst) else "客观(规则)"
        print(f"[load] {cfg.name} ({cfg.scorer}) [{kind}] from {path}")
    return out


def _run_one_scorer(
    cfg: ScorerConfig,
    inst: Any,
    response: str,
    extra_info: dict[str, Any],
    rewards: dict[str, Any],
) -> ScoreResult:
    kwargs = rewards[cfg.name].get("kwargs", {}) or {}
    # 剥离 parquet 兼容用的 _placeholder
    kwargs = {k: v for k, v in kwargs.items() if k != "_placeholder"}
    try:
        return inst.score(response, extra_info, kwargs)
    except Exception as e:  # noqa: BLE001
        return ScoreResult(
            scores={"score": 0.0},
            extra_info={"_error": f"{type(e).__name__}: {e}"},
        )


def _applicable_scorers(
    row: pd.Series,
    scorers: list[tuple[ScorerConfig, Any]],
) -> tuple[dict[str, Any], str, dict[str, Any], list[tuple[ScorerConfig, Any]]]:
    """筛出对本行生效的 scorer (data_source + rewards 命中)."""
    extra_info: dict[str, Any] = dict(row["extra_info"])
    ds = row["data_source"]
    rewards = extra_info.get("rewards", {}) or {}
    applicable = [
        (cfg, inst) for cfg, inst in scorers
        if cfg.is_applicable(ds) and cfg.name in rewards
    ]
    return extra_info, ds, rewards, applicable


def _score_one(
    row: pd.Series,
    scorers: list[tuple[ScorerConfig, Any]],
    subj_pool: ThreadPoolExecutor | None = None,
) -> tuple[list[tuple[ScorerConfig, ScoreResult]], dict[str, Any]]:
    """先跑客观(纯规则)打分器, 再并行跑主观(LLM Judge)打分器."""
    extra_info, _ds, rewards, applicable = _applicable_scorers(row, scorers)
    response: str = row["response"] or ""

    objective = [(c, i) for c, i in applicable if not _is_subjective(i)]
    subjective = [(c, i) for c, i in applicable if _is_subjective(i)]

    per: list[tuple[ScorerConfig, ScoreResult]] = []

    # ---- 阶段1: 客观(纯规则)打分器, 顺序执行 ----
    for cfg, inst in objective:
        result = _run_one_scorer(cfg, inst, response, extra_info, rewards)
        per.append((cfg, result))

    # ---- 阶段2: 主观(LLM Judge)打分器, 并行执行 ----
    if subjective:
        if subj_pool is not None and len(subjective) > 1:
            futs = {
                subj_pool.submit(
                    _run_one_scorer, cfg, inst, response, extra_info, rewards
                ): cfg
                for cfg, inst in subjective
            }
            for fut in as_completed(futs):
                per.append((futs[fut], fut.result()))
        else:
            for cfg, inst in subjective:
                result = _run_one_scorer(
                    cfg, inst, response, extra_info, rewards
                )
                per.append((cfg, result))

    return per, extra_info


def _append_error_audit(lines: list[str], error_counter: Counter) -> None:
    lines.append("## 错误审计汇总")
    if error_counter:
        for (scorer_name, error), count in error_counter.most_common():
            lines.append(f"- {scorer_name}: {count} 次 · {error}")
    else:
        lines.append("- 无 scorer 调用或契约错误")
    lines.append("")


def _compute_metrics(per_row_results: list[dict[str, Any]]) -> dict[str, Any]:
    """基于人工标注 label 与 judge 判定计算混淆矩阵及指标.

    正类 = pos(合格/应挂载), judge pass = total==1.
      TP: 人工pos & judge pass    FP: 人工neg & judge pass (漏抓)
      FN: 人工pos & judge fail(误伤) TN: 人工neg & judge fail (正确拦截)
    仅统计 label ∈ {pos, neg} 的样本; unknown 不计入.
    """
    tp = fp = fn = tn = 0
    for r in per_row_results:
        label = r["label"]
        if label not in ("pos", "neg"):
            continue
        judge_pass = r["total"] >= 1.0 - 1e-9
        if label == "pos" and judge_pass:
            tp += 1
        elif label == "pos" and not judge_pass:
            fn += 1
        elif label == "neg" and judge_pass:
            fp += 1
        else:  # neg & fail
            tn += 1

    labeled = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall_pos = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall_pos / (precision + recall_pos)
          if (precision + recall_pos) else 0.0)
    accuracy = (tp + tn) / labeled if labeled else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "labeled": labeled,
        "precision": precision, "recall_pos": recall_pos, "f1": f1,
        "accuracy": accuracy, "recall_neg": recall_neg,
    }


def _append_metrics(lines: list[str], m: dict[str, Any]) -> None:
    lines.append("## 评估指标 (基于人工标注 label)")
    if m["labeled"] == 0:
        lines.append("- 无 pos/neg 人工标注样本, 跳过指标计算")
        lines.append("")
        return
    lines.append(
        f"- 混淆矩阵: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} "
        f"(有标注 {m['labeled']} 条)"
    )
    lines.append(
        f"- 精确率 Precision = TP/(TP+FP) = {m['precision']*100:.1f}%"
    )
    lines.append(
        f"- 正例召回率 Recall = TP/(TP+FN) = {m['recall_pos']*100:.1f}%"
    )
    lines.append(f"- F1 分数 = {m['f1']*100:.1f}%")
    lines.append(
        f"- 准确率(主客观一致率) = (TP+TN)/N = {m['accuracy']*100:.1f}%"
    )
    lines.append(
        f"- 负例召回率 = TN/(TN+FP) = {m['recall_neg']*100:.1f}%"
    )
    lines.append("")


def cmd_score(args: argparse.Namespace) -> int:
    args.workers = normalize_workers(args.workers)
    df = pd.read_parquet(args.parquet)
    if args.split:
        mask = df["extra_info"].apply(lambda x: x.get("split") == args.split)
        df = df[mask].reset_index(drop=True)
    if args.label:
        mask = df["extra_info"].apply(lambda x: x.get("label") == args.label)
        df = df[mask].reset_index(drop=True)
    if args.sample:
        df = df.head(args.sample).reset_index(drop=True)

    defaults = build_llm_overrides(args.llm_url, args.llm_key, args.llm_model)

    scorers = _load_scorers(args.configs, defaults)

    n = len(df)
    print(f"[score] rows={n} split={args.split} sample={args.sample} "
          f"workers={args.workers}")
    print("[order] 阶段1 客观(纯规则) → 阶段2 主观(LLM Judge, 并行)")
    t0 = time.time()

    per_row_results: list[dict[str, Any] | None] = [None] * n
    label_pass = defaultdict(lambda: [0, 0])  # label -> [pass, total]
    cat_counter: Counter = Counter()
    error_counter: Counter = Counter()

    # 主观打分器行内并行池: 仅在单行串行(workers<=1)时启用, 让单行的多个
    # LLM 维度并行调用; workers>1 时行级并行已提供并发, 不再嵌套以免超配额.
    subj_pool = None
    if args.workers <= 1:
        subj_pool = ThreadPoolExecutor(
            max_workers=MAX_SCORE_WORKERS, thread_name_prefix="subj",
        )

    def _process(i_row: tuple[int, pd.Series]) -> tuple[int, dict[str, Any]]:
        i, row = i_row
        per, extra_info = _score_one(row, scorers, subj_pool=subj_pool)
        agg = aggregate_scores(per)
        return i, {
            "idx": int(i),
            "label": extra_info.get("label", "unknown"),
            "split": extra_info.get("split"),
            "total": agg["total"],
            "details": agg["details"],
            "extras": {cfg.name: result.extra_info for cfg, result in per},
            "_cats": [
                result.extra_info.get("primary_cat")
                for _, result in per
                if result.extra_info.get("primary_cat")
            ],
        }

    tasks = list(df.iterrows())
    if args.workers <= 1:
        results_iter = (_process(t) for t in tasks)
    else:
        pool = ThreadPoolExecutor(max_workers=args.workers,
                                  thread_name_prefix="score")
        futures = [pool.submit(_process, t) for t in tasks]
        results_iter = (fut.result() for fut in as_completed(futures))

    done = 0
    for i, rec in results_iter:
        per_row_results[i] = rec
        label = rec["label"]
        expected_pass = (label == "pos")
        actual_pass = rec["total"] >= 1.0 - 1e-9
        correct = expected_pass == actual_pass
        label_pass[label][0] += int(correct)
        label_pass[label][1] += 1
        for cat in rec["_cats"]:
            cat_counter[cat] += 1
        for scorer_name, extra in rec["extras"].items():
            if extra.get("_error"):
                error_counter[(scorer_name, str(extra["_error"]))] += 1
        done += 1
        if done % max(1, n // 20) == 0 or done == n:
            print(f"  progress {done}/{n} elapsed={time.time()-t0:.1f}s")

    if args.workers > 1:
        pool.shutdown(wait=True)
    if subj_pool is not None:
        subj_pool.shutdown(wait=True)

    per_row_results = [r for r in per_row_results if r is not None]

    dt = time.time() - t0

    # 汇总
    lines: list[str] = []
    lines.append(f"# 评分报告 · split={args.split} · rows={n} · {dt:.1f}s")
    lines.append("")
    metrics = _compute_metrics(per_row_results)
    _append_metrics(lines, metrics)
    lines.append("## 判定准确率 (pos→total==1, neg→total==0)")
    for label, (ok, tot) in sorted(label_pass.items()):
        rate = ok / tot * 100 if tot else 0.0
        lines.append(f"- {label}: {ok}/{tot} = {rate:.1f}%")
    lines.append("")
    lines.append("## 客观打分器主分类分布")
    for cat, c in cat_counter.most_common():
        lines.append(f"- {cat}: {c}")
    lines.append("")
    _append_error_audit(lines, error_counter)
    lines.append("## 前 20 条明细")
    lines.append("| idx | label | total | primary_cat |")
    lines.append("|---|---|---|---|")
    for r in per_row_results[:20]:
        extras = r["extras"].get("mcp_component_format", {})
        lines.append(
            f"| {r['idx']} | {r['label']} | {r['total']:.2f} | "
            f"{extras.get('primary_cat', '-')} |"
        )

    report = "\n".join(lines)
    print(report)

    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n[write] {args.report}")

    if args.dump_details:
        with open(args.dump_details, "w", encoding="utf-8") as f:
            json.dump(per_row_results, f, ensure_ascii=False, indent=2, default=str)
        print(f"[write] {args.dump_details}")
        # 同步写出指标 JSON (与明细同目录, 后缀 _metrics.json)
        metrics_path = os.path.splitext(args.dump_details)[0] + "_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"[write] {metrics_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="runner.cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("score", help="按 rewards 编排跑打分")
    ps.add_argument("--parquet", required=True)
    ps.add_argument("--split", default=None,
                    help="tune / internal_val / eval_final; 缺省不过滤")
    ps.add_argument("--label", default=None, help="pos / neg 过滤")
    ps.add_argument("--sample", type=int, default=0)
    ps.add_argument("--configs", nargs="+", required=True,
                    help="打分器 yaml 路径, 可多个")
    ps.add_argument("--report", default=None, help="markdown 报告输出路径")
    ps.add_argument("--dump-details", default=None,
                    help="逐条明细 JSON dump 路径")
    ps.add_argument(
        "--workers",
        type=int,
        default=8,
        help="LLM 并发线程数, 默认 8, 单进程最多 32",
    )
    ps.add_argument("--llm-url", default=None)
    ps.add_argument("--llm-key", default=None)
    ps.add_argument("--llm-model", default=None)
    ps.set_defaults(func=cmd_score)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
