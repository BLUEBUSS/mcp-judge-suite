"""xlsx → parquet 统一转换脚本.

输入:
  精标数据/MCP人工标注正例.xlsx
    - sheet "评估集500": 评估集正例 501 条
  精标数据/待交付SFT数据.xlsx (标注后产物, sheet "标注结果", 671 条)
  精标数据/MCP人工标注负例.xlsx
    - sheet "工作表1": 负例 244 条

输出:
  data/train_val.parquet  训练/验证正例 (通过 --xlsx 指定交付 SFT 数据, 按 seed=42 划分 tune/internal_val 8:2)
  data/eval_final.parquet 评估集正例 + 负例
  data/corrected_tune.parquet / corrected_validation.parquet 纠正标签切分

parquet schema 严格对齐 数据交付格式/SFT&GRPO.md:
  data_source, prompt, response, reward_model, extra_info

用法:
  python converter/xlsx_to_parquet.py --xlsx 精标数据/待交付SFT数据.xlsx   # 生成 train_val
  python converter/xlsx_to_parquet.py --only eval_final                     # 生成 eval_final + corrected_negative_labels
  python converter/xlsx_to_parquet.py --only corrected_split                # 生成 corrected_tune/validation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from typing import Any, Optional

from datetime import datetime

import openpyxl
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

DATA_SOURCE = "mcp_eval"

CURRENT_TIME_TEXT = "现在是2026年07月02日。"
POS_XLSX = os.path.join(_ROOT, "精标数据/MCP人工标注正例.xlsx")
NEG_XLSX = os.path.join(_ROOT, "精标数据/MCP人工标注负例.xlsx")
OUT_DIR = os.path.join(_ROOT, "data")
CORRECTED_SPLIT_SALT = "mcp-neg-v1"
CORRECTED_VALIDATION_COUNTS = {"neg": 38, "pos": 35}
PAIRED_FEW_SHOT_QUESTIONS = {
    "pcba加工百千",
    "佛山学校主席台棚厂家",
    "鬼灭之刃手表盲盒攻略",
    "席梦思床套",
    "switch2港版发售价",
    "杞县大蒜价格最新行情格今天价格",
    "新款浪琴名匠",
    "几年槐米多少钱一斤哪里收购",
    "曼秀雷敦防晒哪款好用",
    "日产皮卡锋坦对比长城炮数据",
    "内蒙古科大最厉害三个专业",
    "贵州211大学前十名",
    "美国进口叶黄素哪个牌子好,价格多少钱?",
    "1mm螺丝",
    "东南大学专业排名最好的专业有哪些",
    "上海大学名牌专业排名",
    "莱阳梨膏最好三个牌子",
    "抑制猫咪发情的药哪种好一点",
    "船用电机厂家",
    "儿童玩具知名品牌",
    "最便宜的6核12线程CPU",
    "老婆生日礼物40-50",
    "江苏省最好的大学排名",
    "南京公立大专院校排名",
}


# ==========================================================================
# 通用: prompt content 解析 (从完整 prompt 中提取各业务字段)
# ==========================================================================
def parse_prompt_content(content: str) -> dict[str, str]:
    """从完整 prompt 文本中提取各 XML 标签 section.

    prompt content 结构 (来自 qwen3.5 日志):
      <搜索结果>...</搜索结果>
      <智能组件>...</智能组件>
      当前时间：现在是YYYY年MM月DD日。
      <问题>...</问题>
      <初步解答>...</初步解答>
      <后验需求>...</后验需求>

    返回 dict: reference, mcp_data, aladdin, latent_intent, user_query, current_time
    缺失的 section 返回空字符串.
    """
    if not content:
        return {"reference": "", "mcp_data": "", "aladdin": "",
                "latent_intent": "", "user_query": "", "current_time": ""}

    def _extract(tag: str) -> str:
        m = re.search(rf'<{tag}>(.*?)</{tag}>', content, re.DOTALL)
        return m.group(1).strip() if m else ""

    # current_time: "当前时间：现在是YYYY年MM月DD日。"
    ct_match = re.search(r'当前时间[：:]\s*现在是(\d{4}年\d{1,2}月\d{1,2}日)', content)
    current_time = f"现在是{ct_match.group(1)}。" if ct_match else ""

    return {
        "reference": _extract("搜索结果"),
        "mcp_data": _extract("智能组件"),
        "aladdin": _extract("初步解答"),
        "latent_intent": _extract("后验需求"),
        "user_query": _extract("问题"),
        "current_time": current_time,
    }


# ==========================================================================
# 通用: mcp_data 规范化 (拼接多对象 → JSON 数组)
# ==========================================================================
_JSON_OBJECT_RE = re.compile(r'\{(?:[^{}]|\{[^{}]*\})*\}', re.DOTALL)


def normalize_mcp_data(raw: str) -> str:
    """将 xlsx 中可能的多个 JSON 对象拼接转为合法 JSON 数组字符串.

    1260 条中绝大多数只有一个 {"component_name":..., "component_content":...},
    但少数条目的 I 列包含两个连续 JSON 对象 (模型调用了两次 mcp).
    此函数将单个对象保持原样, 多个对象转为 JSON 数组.
    """
    if not raw or not raw.strip():
        return ""
    matches = _JSON_OBJECT_RE.findall(raw)
    if len(matches) <= 1:
        return raw
    # 多对象 → JSON 数组
    valid: list[str] = []
    for m in matches:
        try:
            json.loads(m)
            valid.append(m)
        except json.JSONDecodeError:
            continue
    if not valid:
        return raw
    return "[" + ", ".join(valid) + "]"


# ==========================================================================
# 通用: rewards 编排 (每条样本挂两个 scorer)
# ==========================================================================
def default_rewards() -> dict[str, Any]:
    """rewards 编排. kwargs 空 dict 会被 pyarrow 拒绝, 加 _placeholder 兜底."""
    return {
        "mcp_component_format": {"weight": 1.0, "kwargs": {"_placeholder": ""}},
        "mcp_subjective": {"weight": 1.0, "kwargs": {"_placeholder": ""}},
    }


# ==========================================================================
# 单条 sample 构造
# ==========================================================================
def _build_extra_info(
    *,
    user_query: str,
    reference: str,
    mcp_data: str,
    label: str,
    split: str,
    neg_meta: Optional[dict[str, Any]] = None,
    current_time: Optional[str] = None,
    aladdin: str = "",
    latent_intent: str = "",
) -> dict[str, Any]:
    """构建 extra_info. 缺失字段一律置 "" 以稳定 schema.

    注: 数据交付格式文档 (SFT&GRPO.md) 表格用 `current_date`, JSON 示例用
    `current_time`, GRPO CustomScorer.md prompt 模板用 `{{current_time}}`.
    为兼容两种文档口径, 同时写入两个字段.
    """
    ct = current_time or CURRENT_TIME_TEXT
    info: dict[str, Any] = {
        "user_query": user_query or "",
        "current_time": ct,
        "current_date": ct,  # 兼容 SFT&GRPO.md 表格文档
        "reference": reference or "",
        "aladdin": aladdin or "",
        "latent_intent": latent_intent or "",
        "mcp_data": mcp_data or "",
        "ground_truth": "",
        "label": label,          # pos / neg, 供 harness 计算准召
        "split": split,          # tune / internal_val / eval_final
        "rewards": default_rewards(),
    }
    if neg_meta is not None:
        info["neg_meta"] = neg_meta
    return info


def _build_sample(
    *,
    user_query: str,
    prompt_content: str,
    response: str,
    reference: str,
    mcp_data: str,
    label: str,
    split: str,
    neg_meta: Optional[dict[str, Any]] = None,
    current_time: Optional[str] = None,
    aladdin: str = "",
    latent_intent: str = "",
) -> dict[str, Any]:
    """构建单条样本. reference/mcp_data/aladdin/latent_intent 优先用 prompt content
    解析结果 (ground truth), 如未提供则回退到调用方传入的值."""
    parsed = parse_prompt_content(prompt_content) if prompt_content else {}
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": prompt_content or user_query or ""}],
        "response": response or "",
        "reward_model": {"_placeholder": ""},
        "extra_info": _build_extra_info(
            user_query=parsed.get("user_query") or user_query,
            reference=parsed.get("reference") or reference,
            mcp_data=parsed.get("mcp_data") or mcp_data,
            label=label,
            split=split,
            neg_meta=neg_meta,
            current_time=parsed.get("current_time") or current_time or None,
            aladdin=parsed.get("aladdin") or aladdin,
            latent_intent=parsed.get("latent_intent") or latent_intent,
        ),
    }


# ==========================================================================
# sheet 读取
# ==========================================================================
def _read_pos_sheet(path: str, sheet: str) -> list[tuple[str, str, str, str, str, str]]:
    """读取正例 sheet, 返回 [(question, prompt_content, response, rag, mcp_data, current_time)].

    评估集500 sheet 列结构:
      A SessionID / B 序号 / C 问题 / D 当前时间 / E 分类 / F 回复 /
      G 初标打分 / H RAG / I <无header, mcp_data JSON>
      最后追加的 content 列 (header='content') 为完整 prompt 文本
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    content_col_idx = None
    for i, h in enumerate(header_row):
        if h == 'content':
            content_col_idx = i
            break
    rows: list[tuple[str, str, str, str, str, str]] = []
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        if len(r) < 9 or r[2] is None:
            continue
        content = ""
        if content_col_idx is not None and content_col_idx < len(r):
            content = str(r[content_col_idx] or "")
        ct_val = r[3]
        if isinstance(ct_val, datetime):
            current_time = _datetime_to_current_time(ct_val)
        else:
            current_time = str(ct_val or "")
        rows.append((
            str(r[2]),          # 问题
            content,            # prompt content
            str(r[5] or ""),    # 回复
            str(r[7] or ""),    # RAG
            str(r[8] or ""),    # mcp_data
            current_time,       # 当前时间
        ))
    return rows


def _read_neg_sheet(path: str, sheet: str) -> list[dict[str, Any]]:
    """读取负例 sheet, 返回结构化 dict list (含 neg_meta).

    负例 xlsx 当前列结构:
      A SessionID / B 序号 / C 问题 / D 当前时间 / E 分类 / F 回复 /
      G 最终分数 / H 最终错误类型 / I 最终原因 / J 最终Hint / K RAG /
      L DeepSeek回复（实际为 mcp_data JSON）.
      最后追加的 content 列 (header='content') 为完整 prompt 文本
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    content_col_idx = None
    for i, h in enumerate(header_row):
        if h == 'content':
            content_col_idx = i
            break
    out: list[dict[str, Any]] = []
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        if len(r) < 12 or r[2] is None:
            continue
        final_score = r[6]
        content = ""
        if content_col_idx is not None and content_col_idx < len(r):
            content = str(r[content_col_idx] or "")
        ct_val = r[3]
        if isinstance(ct_val, datetime):
            current_time_str = _datetime_to_current_time(ct_val)
        else:
            current_time_str = str(ct_val or "")
        out.append({
            "session_id": str(r[0] or ""),
            "sequence": str(r[1] or ""),
            "question": str(r[2]),
            "prompt_content": content,
            "response": str(r[5] or ""),
            "current_time_orig": current_time_str,
            "final_score": float(final_score or 0),
            "label": "pos" if float(final_score or 0) >= 0.5 else "neg",
            "original_score": float(final_score or 0),
            "corrected_score": float(final_score or 0),
            "score_source": "final_score",
            "final_error_type": str(r[7] or ""),
            "final_reason": str(r[8] or ""),
            "is_boundary_case": "",
            "final_hint": str(r[9] or ""),
            "rag": str(r[10] or ""),
            "mcp_data": str(r[11] or ""),
        })
    return out


# ==========================================================================
# 数据集划分
# ==========================================================================
def normalize_query(value: str) -> str:
    """归一化 query，用于稳定分组，避免同文异形跨 tune/validation。"""
    normalized = unicodedata.normalize("NFKC", value or "").lower()
    return "".join(char for char in normalized if char.isalnum())


def _stable_split_key(label: str, normalized_query: str) -> str:
    payload = f"{CORRECTED_SPLIT_SALT}\0{label}\0{normalized_query}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_corrected_split(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    """按标签稳定切分纠正数据，并把 paired few-shot 及同 query 数据锁在 tune。"""
    few_shot_queries = {normalize_query(value) for value in PAIRED_FEW_SHOT_QUESTIONS}
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        key = (str(row["label"]), normalize_query(str(row["question"])))
        groups.setdefault(key, []).append(index)

    validation_indices: list[int] = []
    for label, target_count in CORRECTED_VALIDATION_COUNTS.items():
        candidates = [
            (normalized_query, indices)
            for (group_label, normalized_query), indices in groups.items()
            if group_label == label and normalized_query not in few_shot_queries
        ]
        candidates.sort(key=lambda item: _stable_split_key(label, item[0]))
        selected_count = 0
        for _, indices in candidates:
            if selected_count + len(indices) > target_count:
                continue
            validation_indices.extend(indices)
            selected_count += len(indices)
            if selected_count == target_count:
                break
        if selected_count != target_count:
            raise ValueError(
                f"无法生成纠正数据切分: label={label}, target={target_count}, selected={selected_count}"
            )

    validation_set = set(validation_indices)
    tune_indices = [index for index in range(len(rows)) if index not in validation_set]
    few_shot_indices = [
        index
        for index, row in enumerate(rows)
        if normalize_query(str(row["question"])) in few_shot_queries
    ]
    if len(few_shot_indices) != len(PAIRED_FEW_SHOT_QUESTIONS):
        raise ValueError(
            "paired few-shot 未完整匹配: "
            f"expected={len(PAIRED_FEW_SHOT_QUESTIONS)}, actual={len(few_shot_indices)}"
        )
    return {
        "tune_indices": sorted(tune_indices),
        "validation_indices": sorted(validation_indices),
        "few_shot_indices": sorted(few_shot_indices),
    }


def _datetime_to_current_time(dt: datetime) -> str:
    """把 xlsx 的 datetime 列转为 '现在是YYYY年MM月DD日。' 格式."""
    return f"现在是{dt.year}年{dt.month:02d}月{dt.day:02d}日。"


def _read_delivery_sft_sheet(path: str, sheet: str) -> list[tuple[str, str, str, str, str, str]]:
    """读取交付SFT正例 sheet, 返回 [(question, prompt_content, response, rag, mcp_data, current_time)].

    交付SFT xlsx 列结构 (sheet 标注结果):
      A SessionID / B 序号 / C 问题 / D 当前时间(空) / E 分类(空) /
      F 回复 / G 初标人 / H 初标打分 / ... / V 最终分数 / W 最终错误类型 /
      X 最终原因 / Y 最终Hint / Z RAG / AA DeepSeek回复(mcp_data) /
      AB Gemini回复(空) / AC 豆包回复(空) / AD 模型检查点 / AE 算法检测 /
      ... / 最后追加 content 列 (header='content') 为完整 prompt 文本
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    content_col_idx = None
    for i, h in enumerate(header_row):
        if h == 'content':
            content_col_idx = i
            break
    rows: list[tuple[str, str, str, str, str, str]] = []
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        # C=2 问题, F=5 回复, Z=25 RAG, AA=26 DeepSeek回复(mcp_data)
        if len(r) < 27 or r[2] is None:
            continue
        ct_val = r[3]
        if isinstance(ct_val, datetime):
            current_time = _datetime_to_current_time(ct_val)
        elif ct_val:
            current_time = str(ct_val)
        else:
            current_time = CURRENT_TIME_TEXT
        content = ""
        if content_col_idx is not None and content_col_idx < len(r):
            content = str(r[content_col_idx] or "")
        rows.append((
            str(r[2]),
            content,
            str(r[5] or ""),
            str(r[25] or ""),
            normalize_mcp_data(str(r[26] or "")),
            current_time,
        ))
    return rows


def build_delivery_sft(xlsx_path: str) -> list[dict[str, Any]]:
    """从 待交付SFT数据.xlsx 构建全部正例 parquet 数据."""
    rows = _read_delivery_sft_sheet(xlsx_path, "标注结果")
    tune_idx, val_idx = split_train_val(rows, val_ratio=0.2, seed=42)
    val_set = set(val_idx)
    samples: list[dict[str, Any]] = []
    for i, (q, content, resp, rag, mcp, current_time) in enumerate(rows):
        split = "internal_val" if i in val_set else "tune"
        samples.append(_build_sample(
            user_query=q,
            prompt_content=content,
            response=resp,
            reference=rag,
            mcp_data=mcp,
            label="pos", split=split,
            current_time=current_time or None,
        ))
    print(f"[delivery_sft] total={len(samples)} tune={len(tune_idx)} val={len(val_idx)}")
    return samples


def split_train_val(
    rows: list[Any],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    n = len(rows)
    idxs = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    val_size = int(round(n * val_ratio))
    val_idx = sorted(idxs[:val_size])
    tune_idx = sorted(idxs[val_size:])
    return tune_idx, val_idx


# ==========================================================================
# 主流程
# ==========================================================================
def build_train_val() -> list[dict[str, Any]]:
    """从评估集500正例构建 train_val.parquet (备用入口, 推荐 --xlsx 模式)."""
    rows = _read_pos_sheet(POS_XLSX, "评估集500")
    tune_idx, val_idx = split_train_val(rows, val_ratio=0.2, seed=42)
    val_set = set(val_idx)
    samples: list[dict[str, Any]] = []
    for i, (q, content, resp, rag, mcp, current_time) in enumerate(rows):
        split = "internal_val" if i in val_set else "tune"
        samples.append(_build_sample(
            user_query=q,
            prompt_content=content,
            response=resp,
            reference=rag,
            mcp_data=mcp,
            label="pos", split=split,
            current_time=current_time or None,
        ))
    print(f"[train_val] total={len(samples)} tune={len(tune_idx)} val={len(val_idx)}")
    return samples


def build_corrected_tune_validation() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """构建纠正标签 tune/validation 产物和可审计 manifest。"""
    rows = _read_neg_sheet(NEG_XLSX, "工作表1")
    split = build_corrected_split(rows)
    validation_set = set(split["validation_indices"])
    few_shot_set = set(split["few_shot_indices"])
    tune_samples: list[dict[str, Any]] = []
    validation_samples: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        split_name = "corrected_validation" if index in validation_set else "corrected_tune"
        neg_meta = {
            "source_index": index,
            "final_score": row["final_score"],
            "original_score": row["original_score"],
            "corrected_score": row["corrected_score"],
            "score_source": row["score_source"],
            "final_error_type": row["final_error_type"],
            "final_reason": row["final_reason"],
            "is_boundary_case": row["is_boundary_case"],
            "is_paired_few_shot": index in few_shot_set,
        }
        sample = _build_sample(
            user_query=row["question"],
            prompt_content=row.get("prompt_content", ""),
            response=row["response"],
            reference=row["rag"],
            mcp_data=row["mcp_data"],
            label=row["label"], split=split_name,
            neg_meta=neg_meta,
            current_time=row.get("current_time_orig") or None,
        )
        target = validation_samples if index in validation_set else tune_samples
        target.append(sample)
        manifest_rows.append({
            "source_index": index,
            "query": row["question"],
            "query_normalized": normalize_query(row["question"]),
            "label": row["label"],
            "split": split_name,
            "is_paired_few_shot": index in few_shot_set,
        })
    manifest = {
        "version": 1,
        "salt": CORRECTED_SPLIT_SALT,
        "counts": {
            "total": len(rows),
            "tune": len(tune_samples),
            "validation": len(validation_samples),
            "validation_neg": sum(
                row["extra_info"]["label"] == "neg" for row in validation_samples
            ),
            "validation_pos": sum(
                row["extra_info"]["label"] == "pos" for row in validation_samples
            ),
            "paired_few_shot": len(few_shot_set),
        },
        "rows": manifest_rows,
    }
    return tune_samples, validation_samples, manifest


def build_eval_final() -> list[dict[str, Any]]:
    pos_rows = _read_pos_sheet(POS_XLSX, "评估集500")
    samples: list[dict[str, Any]] = []
    for q, content, resp, rag, mcp, current_time in pos_rows:
        samples.append(_build_sample(
            user_query=q, prompt_content=content,
            response=resp,
            reference=rag, mcp_data=mcp,
            label="pos", split="eval_final",
            current_time=current_time or None,
        ))
    neg_rows = _read_neg_sheet(NEG_XLSX, "工作表1")
    for row in neg_rows:
        neg_meta = {
            "final_score": row["final_score"],
            "original_score": row["original_score"],
            "corrected_score": row["corrected_score"],
            "score_source": row["score_source"],
            "final_error_type": row["final_error_type"],
            "final_reason": row["final_reason"],
            "is_boundary_case": row["is_boundary_case"],
            "final_hint": row["final_hint"],
        }
        samples.append(_build_sample(
            user_query=row["question"], prompt_content=row.get("prompt_content", ""),
            response=row["response"],
            reference=row["rag"], mcp_data=row["mcp_data"],
            label=row["label"], split="eval_final", neg_meta=neg_meta,
            current_time=row.get("current_time_orig") or None,
        ))
    corrected_pos = sum(row["label"] == "pos" for row in neg_rows)
    corrected_neg = sum(row["label"] == "neg" for row in neg_rows)
    print(
        f"[eval_final] total={len(samples)} base_pos={len(pos_rows)} "
        f"corrected_pos={corrected_pos} corrected_neg={corrected_neg}"
    )
    return samples


def to_dataframe(samples: list[dict[str, Any]]) -> pd.DataFrame:
    """把 samples 落成 DataFrame.

    Parquet 契约要求 extra_info / reward_model 保持 dict 结构 (框架直接读 key).
    pyarrow 不允许写空 struct, 因此所有可能为空的嵌套 dict 已在构造阶段填入
    _placeholder 子字段, 打分器忽略未知 key.
    """
    return pd.DataFrame(samples)


def write_parquet(samples: list[dict[str, Any]], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = to_dataframe(samples)
    # 为保证 pyarrow 能序列化嵌套 dict/list, 用默认 engine (pyarrow)
    df.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"[write] {out_path} rows={len(df)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument(
        "--xlsx",
        default=None,
        help="指定交付 SFT xlsx 文件路径 (如 精标数据/交付SFT.xlsx)",
    )
    parser.add_argument(
        "--only",
        choices=["train_val", "eval_final", "corrected_split"],
        default=None,
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.xlsx:
        # 交付 SFT 模式: 从指定 xlsx 生成 train_val.parquet
        samples = build_delivery_sft(args.xlsx)
        write_parquet(samples, os.path.join(args.out_dir, "train_val.parquet"))
        return 0

    if args.only in (None, "train_val"):
        tv = build_train_val()
        write_parquet(tv, os.path.join(args.out_dir, "train_val.parquet"))

    if args.only in (None, "corrected_split"):
        tune, validation, manifest = build_corrected_tune_validation()
        write_parquet(tune, os.path.join(args.out_dir, "corrected_tune.parquet"))
        write_parquet(
            validation,
            os.path.join(args.out_dir, "corrected_validation.parquet"),
        )
        manifest_path = os.path.join(_ROOT, "reports/corrected_split_manifest.json")
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
        print(f"[write] {manifest_path} rows={len(manifest['rows'])}")

    if args.only in (None, "eval_final"):
        ef = build_eval_final()
        write_parquet(ef, os.path.join(args.out_dir, "eval_final.parquet"))
        corrected_rows = ef[-len(_read_neg_sheet(NEG_XLSX, "工作表1")):]
        write_parquet(
            corrected_rows,
            os.path.join(args.out_dir, "corrected_negative_labels.parquet"),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
