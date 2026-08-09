"""把 parquet 逐条导出为独立 JSON 文件, 便于人工检查.

用法:
  python converter/parquet_to_json_files.py \
    --parquet data/mcp2500_eval.parquet \
    --out-dir data/mcp2500_json

每条样本输出一个 {序号}.json, 保留完整 5 字段结构 (data_source / prompt /
response / reward_model / extra_info), UTF-8 缩进便于阅读.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _to_plain(obj):
    """把 numpy / pandas 结构递归转成原生 python 类型, 保证 json 可序列化."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_plain(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pad", type=int, default=4,
                        help="文件名序号补零位数, 默认4")
    parser.add_argument("--limit", type=int, default=0,
                        help="只导出前 N 条, 0 表示全部")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    if args.limit > 0:
        df = df.head(args.limit)
    os.makedirs(args.out_dir, exist_ok=True)

    for i, row in df.iterrows():
        record = {
            "data_source": row["data_source"],
            "prompt": _to_plain(row["prompt"]),
            "response": row["response"],
            "reward_model": _to_plain(row["reward_model"]),
            "extra_info": _to_plain(row["extra_info"]),
        }
        fn = os.path.join(args.out_dir, f"{i:0{args.pad}d}.json")
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    print(f"[write] {len(df)} 个 json → {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
