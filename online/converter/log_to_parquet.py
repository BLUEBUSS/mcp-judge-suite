"""将 qwen3.5 日志 JSONL 转为本项目 parquet 格式.

用法:
  python converter/log_to_parquet.py \
    --log 待评估数据/qwen3.5-plus_20260702_1000条.json \
    --out data/qwen_eval.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATA_SOURCE = "mcp_eval"
CURRENT_TIME_TEXT = "现在是2026年07月02日。"


def parse_prompt_content(content):
    if not content:
        return {"reference": "", "mcp_data": "", "current_time": "",
                "user_query": "", "aladdin": "", "latent_intent": ""}

    def _extract(tag):
        m = re.search(rf'<{tag}>(.*?)</{tag}>', content, re.DOTALL)
        return m.group(1).strip() if m else ""

    ct_match = re.search(
        r'当前时间[：:]\s*现在是(\d{4}年\d{1,2}月\d{1,2}日)', content)
    current_time = f"现在是{ct_match.group(1)}。" if ct_match else CURRENT_TIME_TEXT
    return {
        "reference": _extract("搜索结果"),
        "mcp_data": _extract("智能组件"),
        "current_time": current_time,
        "user_query": _extract("问题"),
        "aladdin": _extract("初步解答"),
        "latent_intent": _extract("后验需求"),
    }


def default_rewards():
    return {
        "mcp_component_format": {"weight": 1.0, "kwargs": {"_placeholder": ""}},
        "mcp_subjective": {"weight": 1.0, "kwargs": {"_placeholder": ""}},
    }


def _get_user_content(gr):
    if not gr:
        return ""
    try:
        req = json.loads(gr) if isinstance(gr, str) else gr
    except Exception:
        return ""
    msgs = req.get("messages", []) if isinstance(req, dict) else []
    last = ""
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, str):
                last = c
    return last


def _extract_prompt_response(r):
    """兼容两种日志格式:
    A) qwen: generation_request(JSON) + generation_response
    B) mcp0714: prompt(str) + response
    返回 (content, response, query)
    """
    query = str(r.get("query", ""))
    # 格式 B: 直接 prompt 字符串 + response (兼容 org_model_response)
    if "prompt" in r and ("response" in r or "org_model_response" in r):
        p = r.get("prompt")
        if isinstance(p, str):
            content = p
        elif isinstance(p, list):
            content = ""
            for m in p:
                if isinstance(m, dict) and m.get("role") == "user":
                    content = m.get("content", "")
        else:
            content = ""
        response = str(r.get("response") or r.get("org_model_response") or "")
        return content, response, query
    # 格式 A: generation_request + generation_response
    content = _get_user_content(r.get("generation_request"))
    return content, str(r.get("generation_response", "")), query


def build_samples(log_path):
    samples = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            content, response, query = _extract_prompt_response(r)
            parsed = parse_prompt_content(content)
            info = {
                "user_query": parsed.get("user_query") or query,
                "current_time": parsed.get("current_time") or CURRENT_TIME_TEXT,
                "current_date": parsed.get("current_time") or CURRENT_TIME_TEXT,
                "reference": parsed.get("reference", ""),
                "aladdin": parsed.get("aladdin", ""),
                "latent_intent": parsed.get("latent_intent", ""),
                "mcp_data": parsed.get("mcp_data", ""),
                "ground_truth": "",
                "label": "unknown",
                "split": "eval",
                "rewards": default_rewards(),
            }
            samples.append({
                "data_source": DATA_SOURCE,
                "prompt": [{"role": "user", "content": content or query}],
                "response": response,
                "reward_model": {"_placeholder": ""},
                "extra_info": info,
            })
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", default=os.path.join(_ROOT, "data/qwen_eval.parquet"))
    args = parser.parse_args()

    samples = build_samples(args.log)
    df = pd.DataFrame(samples)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False, engine="pyarrow")
    print(f"[write] {args.out} rows={len(df)}")

    # 统计含 guide 的比例
    has_guide = sum(1 for s in samples if "<guide>" in s["response"])
    print(f"含 <guide> 挂载的回复: {has_guide}/{len(samples)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
