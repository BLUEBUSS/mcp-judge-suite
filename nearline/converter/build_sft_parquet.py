"""生成筛选后 SFT 交付 parquet.

基于置信度的分层交付:
  - high:  overall_confidence >= 0.9 AND pass  (适合 SFT 冷启动种子)
  - mid:   0.6 <= confidence < 0.9  AND pass  (常规 SFT / GRPO)
  - low:   confidence < 0.6 OR fail          (人工审队列 / GRPO 边界)

用法:
  # 默认: 输出全部 pass 的 (与旧行为兼容)
  python converter/build_sft_parquet.py

  # 分层输出:
  python converter/build_sft_parquet.py --split-by-confidence yes
  # → data/sft_selected_high.parquet
  # → data/sft_selected_mid.parquet
  # → data/sft_selected_low.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


HIGH_CONF = 0.9
MID_CONF = 0.6


def _load_report(report_path: str) -> dict[int, dict]:
    with open(report_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    out: dict[int, dict] = {}
    for r in rows:
        extras = r.get("extras") or {}
        out[r["idx"]] = {
            "total": r["total"],
            "details": r["details"],
            "subjective": extras.get("mcp_subjective", {}),
        }
    return out


def _attach_scores(
    df: pd.DataFrame,
    score_map: dict[int, dict],
    tag: str,
) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    new_extras = []
    for i, row in df.iterrows():
        ex = dict(row["extra_info"])
        if i in score_map:
            ex[f"{tag}_score"] = score_map[i]
        new_extras.append(ex)
    df["extra_info"] = new_extras
    return df


def _classify_confidence(score_info: dict, is_pass: bool) -> str:
    """按置信度切三档.

    合并后 confidence 取 subjective 的 fluency/relevance 分数均值 (0~100→0~1).
    - high:  overall_confidence >= 0.9  AND pass
    - mid:   0.6 <= confidence < 0.9    AND pass
    - low:   confidence < 0.6           OR fail
    """
    if not is_pass:
        return "low"
    subj = score_info.get("subjective") or {}
    confidences: list[float] = []
    for key in ("fluency_score", "relevance_score"):
        c = subj.get(key)
        if isinstance(c, (int, float)):
            confidences.append(float(c))
    if not confidences:
        return "high"
    conf = sum(confidences) / len(confidences)
    if conf > 1.0:  # LLM 输出 0~100 整数
        conf = conf / 100.0
    if conf >= HIGH_CONF:
        return "high"
    if conf >= MID_CONF:
        return "mid"
    return "low"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tune-report",
        default=os.path.join(_ROOT, "reports/tune_score.json"),
    )
    parser.add_argument(
        "--eval-report",
        default=os.path.join(_ROOT, "reports/eval_score.json"),
    )
    parser.add_argument("--split-by-confidence", default="no",
                        choices=["yes", "no"],
                        help="按置信度分层输出 (high/mid/low 3 份 parquet)")
    parser.add_argument(
        "--out",
        default=os.path.join(_ROOT, "data/sft_selected.parquet"),
    )
    parser.add_argument("--score-tag", default="scored")
    args = parser.parse_args()

    tune_map = _load_report(args.tune_report)
    eval_map = _load_report(args.eval_report)

    tune_df = pd.read_parquet(os.path.join(_ROOT, "data/train_val.parquet"))
    tune_df = tune_df[
        tune_df["extra_info"].apply(lambda x: x.get("split") == "tune")
    ].reset_index(drop=True)

    eval_df = pd.read_parquet(os.path.join(_ROOT, "data/eval_final.parquet"))
    eval_pos = eval_df[
        eval_df["extra_info"].apply(lambda x: x.get("label") == "pos")
    ].reset_index(drop=True)

    tune_scored = _attach_scores(tune_df, tune_map, args.score_tag)
    eval_scored = _attach_scores(eval_pos, eval_map, args.score_tag)

    # 组装 (idx, is_pass, confidence_band) 元组
    def _build_bands(df: pd.DataFrame, sm: dict[int, dict], label: str):
        bands: dict[str, list[int]] = {"high": [], "mid": [], "low": []}
        for i in range(len(df)):
            info = sm.get(i, {})
            is_pass = info.get("total", 0.0) >= 0.99
            band = _classify_confidence(info, is_pass)
            bands[band].append(i)
        print(f"[{label}] bands: "
              f"high={len(bands['high'])}, "
              f"mid={len(bands['mid'])}, "
              f"low={len(bands['low'])}")
        return bands

    tune_bands = _build_bands(tune_scored, tune_map, "tune")
    eval_bands = _build_bands(eval_scored, eval_map, "eval")

    if args.split_by_confidence == "no":
        # 兼容旧行为: 只输出 total>=0.99 的全部 (high+mid)
        keep_tune = sorted(tune_bands["high"] + tune_bands["mid"])
        keep_eval = sorted(eval_bands["high"] + eval_bands["mid"])
        tune_out = tune_scored.iloc[keep_tune].reset_index(drop=True)
        eval_out = eval_scored.iloc[keep_eval].reset_index(drop=True)
        combined = pd.concat([tune_out, eval_out], ignore_index=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        combined.to_parquet(args.out, index=False, engine="pyarrow")
        print(f"[write] {args.out}  rows={len(combined)}")
    else:
        # 分层输出
        for band in ("high", "mid", "low"):
            tune_slice = tune_scored.iloc[
                sorted(tune_bands[band])
            ].reset_index(drop=True)
            eval_slice = eval_scored.iloc[
                sorted(eval_bands[band])
            ].reset_index(drop=True)
            combined = pd.concat([tune_slice, eval_slice], ignore_index=True)
            base, ext = os.path.splitext(args.out)
            out_path = f"{base}_{band}{ext}"
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            combined.to_parquet(out_path, index=False, engine="pyarrow")
            print(f"[write] {out_path}  rows={len(combined)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

