"""RewardScorer 基类 + ScoreResult + 共享 helper.

底层 LLM 调用由随交付包内置的 `reward/llm_api.py` 提供，契约完全对齐。

保留在本文件的业务 helper:
- preprocess_response  (剥思维链 + 尾部 XML)
- load_prompt_template (LRU 缓存 + 占位符别名)
- fill_prompt_template (变量替换 + 别名映射)
- fallback_parse_json  (轻量兜底)
- extract_final_response
- strip_xml
- to_json_str
- safe_float
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional, Tuple

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ==========================================================================
# 加载交付包内置的 LLM API 客户端
# ==========================================================================
from .llm_api import (
    call_api as _skill_call_api,
    call_llm as _skill_call_llm,
    call_llm_with_deadline as _skill_call_llm_with_deadline,
    run_with_deadline as _skill_run_with_deadline,
    safe_json_loads as _skill_safe_json_loads,
)


# ==========================================================================
# ScoreResult (业务契约)
# ==========================================================================
class ScoreResult(BaseModel):
    """单个 scorer 的打分结果.

    - scores: 该 scorer 产出的一个或多个标量分数 (key -> value).
              其中 'score' 为最终得分, 其余仅作为统计展示.
    - extra_info: 该 scorer 的调试信息 (judge 原文、命中规则等).
    """
    scores: dict[str, float] = Field(default_factory=dict)
    extra_info: dict[str, Any] = Field(default_factory=dict)


# ==========================================================================
# Prompt 缓存 — LRU 防无界增长 (业务侧扩展, skill 不管这个)
# ==========================================================================
_PROMPT_CACHE_MAX = int(os.environ.get("MCP_JUDGE_REWARD_PROMPT_CACHE_MAX", "128"))
_PROMPT_CACHE: OrderedDict[str, Tuple[float, str]] = OrderedDict()
_PROMPT_CACHE_LOCK = threading.Lock()


def _prompt_cache_get(path: str, mtime: float) -> Optional[str]:
    with _PROMPT_CACHE_LOCK:
        entry = _PROMPT_CACHE.get(path)
        if entry is not None and entry[0] == mtime:
            _PROMPT_CACHE.move_to_end(path)
            return entry[1]
    return None


def _prompt_cache_put(path: str, mtime: float, text: str) -> None:
    with _PROMPT_CACHE_LOCK:
        _PROMPT_CACHE[path] = (mtime, text)
        _PROMPT_CACHE.move_to_end(path)
        while len(_PROMPT_CACHE) > _PROMPT_CACHE_MAX:
            _PROMPT_CACHE.popitem(last=False)


# ==========================================================================
# 尾部 XML 剥离 (业务专用)
# ==========================================================================
_TRAILING_TAGS = (
    "direct_answer",
    "expire_time",
    "expire_reason",
    "is_personalized",
    "personalization_reason",
    "query_rewrite",
)


def _strip_trailing_xml_tags(text: str) -> str:
    if not text:
        return text
    changed = True
    cur = text.rstrip()
    while changed:
        changed = False
        for tag in _TRAILING_TAGS:
            pat = re.compile(rf"<{tag}\b[^>]*>.*?</{tag}>\s*$", re.DOTALL)
            new = pat.sub("", cur).rstrip()
            if new != cur:
                cur = new
                changed = True
    return cur


# ==========================================================================
# 占位符别名映射 (业务: 兼容文档示例 prompt)
# ==========================================================================
_PLACEHOLDER_ALIASES: dict[str, str] = {
    "{{query}}": "{{user_query}}",
    "{{model_output}}": "{{model_response}}",
    "{{current_date}}": "{{current_time}}",
}


def _resolve_aliases(template: str) -> str:
    for alias, canonical in _PLACEHOLDER_ALIASES.items():
        template = template.replace(alias, canonical)
    return template


# ==========================================================================
# RewardScorer 基类
# ==========================================================================
class RewardScorer:
    """所有自定义打分器的基类.

    子类必须实现 score(); 可通过 self.<helper>(...) 调用共享方法.
    底层 LLM 调用委托给 skill 模块.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        self.params: dict[str, Any] = dict(params or {})

    # ------------------------------------------------------------------
    # 抽象接口
    # ------------------------------------------------------------------
    def score(
        self,
        response: str,
        input_extra_info: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> ScoreResult:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 1. preprocess_response (业务: 剥思维链 + 尾部特定 XML 标签)
    # ------------------------------------------------------------------
    def preprocess_response(self, response: str) -> str:
        final = self.extract_final_response(response) or ""
        return _strip_trailing_xml_tags(final)

    # ------------------------------------------------------------------
    # 2. load_prompt_template (业务: 加载 prompt 文件, LRU 缓存, 别名解析)
    # ------------------------------------------------------------------
    @staticmethod
    def load_prompt_template(
        prompt_file: str = "",
        prompt_template_file: str = "",
    ) -> str:
        """按 (path, mtime) 进程内 LRU 缓存读取 prompt 文件.

        路径解析:
          1. 绝对路径 → 直接使用
          2. MCP_JUDGE_PROMPTS_ROOT env + 相对路径
          3. 相对于 CWD

        兼容签名: 位置参数 prompt_file 或 keyword prompt_template_file 均可.
        """
        path = prompt_file or prompt_template_file
        if not path:
            raise ValueError("prompt_file 为空")
        if not os.path.isabs(path):
            prompts_root = os.environ.get("MCP_JUDGE_PROMPTS_ROOT", "")
            if prompts_root:
                candidate = os.path.join(prompts_root, path)
                if os.path.exists(candidate):
                    path = candidate
            if not os.path.isabs(path):
                path = os.path.abspath(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"prompt 文件不存在: {path}")
        mtime = os.path.getmtime(path)
        cached = _prompt_cache_get(path, mtime)
        if cached is not None:
            return cached
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        text = _resolve_aliases(text)
        _prompt_cache_put(path, mtime, text)
        return text

    # ------------------------------------------------------------------
    # fill_prompt_template (业务: 占位符替换 + 别名映射)
    # ------------------------------------------------------------------
    @staticmethod
    def fill_prompt_template(prompt_template: str,
                             variables: dict[str, str]) -> str:
        out = _resolve_aliases(prompt_template)
        for k, v in variables.items():
            out = out.replace(k, "" if v is None else str(v))
        return out

    # ------------------------------------------------------------------
    # 3. call_api (委托 skill)
    # ------------------------------------------------------------------
    @staticmethod
    def call_api(
        prompt: str,
        url: str = "",
        key: str = "",
        model: str = "",
        temperature: float = 0.01,
        top_p: float = 0.95,
        max_tokens: int = 1024 * 8,
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 5.0,
        log_prefix: str = "call_api",
        enable_thinking: bool = True,
    ) -> Tuple[Any, str]:
        """委托给 skill.llm_api.call_api. 契约完全一致."""
        if not url:
            logger.warning("[%s] url 为空, 跳过调用", log_prefix)
            return (None, "")
        return _skill_call_api(
            prompt=prompt,
            url=url,
            key=key,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            log_prefix=log_prefix,
            enable_thinking=enable_thinking,
        )

    # ------------------------------------------------------------------
    # 4. safe_json_loads (委托 skill)
    # ------------------------------------------------------------------
    @staticmethod
    def safe_json_loads(content: str) -> Optional[Any]:
        return _skill_safe_json_loads(content)

    # ------------------------------------------------------------------
    # 5. safe_float (业务: skill 未提供)
    # ------------------------------------------------------------------
    @staticmethod
    def safe_float(value: Any, default: float = float("nan")) -> float:
        try:
            return float(value)
        except Exception:
            return default

    # ------------------------------------------------------------------
    # 6. fallback_parse_json (业务: 轻量版, 仅处理 think + markdown 围栏)
    # ------------------------------------------------------------------
    def fallback_parse_json(self, raw_response: str) -> Optional[Any]:
        if raw_response is None:
            return None
        text = str(raw_response).strip()
        if not text:
            return None
        if "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
        try:
            return json.loads(text)
        except Exception:
            # 常见弱模型 JSON 瑕疵：对象/数组末项后多一个逗号。
            repaired = re.sub(r",\s*([}\]])", r"\1", text)
            if repaired == text:
                return None
            try:
                return json.loads(repaired)
            except Exception:
                return None

    # ------------------------------------------------------------------
    # 7. run_with_deadline (委托 skill)
    # ------------------------------------------------------------------
    @staticmethod
    def run_with_deadline(
        fn: Callable[..., Any],
        deadline_s: float,
        fallback_record: Any,
        log_tag: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return _skill_run_with_deadline(
            fn, deadline_s, fallback_record, log_tag, *args, **kwargs,
        )

    # ------------------------------------------------------------------
    # 8. to_json_str (业务: 递归转 numpy)
    # ------------------------------------------------------------------
    @staticmethod
    def to_json_str(obj: Any, ensure_ascii: bool = False) -> str:
        return json.dumps(_to_jsonable(obj), ensure_ascii=ensure_ascii)

    # ------------------------------------------------------------------
    # 9. strip_xml (业务)
    # ------------------------------------------------------------------
    @staticmethod
    def strip_xml(text: str) -> str:
        if not text:
            return ""
        prev = None
        cur = text
        while prev != cur:
            prev = cur
            cur = re.sub(r"<([a-zA-Z0-9_:-]+)[^>]*>.*?</\1>", "", cur,
                         flags=re.DOTALL)
        cur = re.sub(r"<[^>]+>", "", cur)
        cur = re.sub(r"\[citation:\d+\]", "", cur)
        cur = re.sub(r"https?://\S+", "", cur)
        cur = re.sub(r"[*#`_\[\]()\\]", "", cur)
        return cur

    # ------------------------------------------------------------------
    # 10. extract_final_response (业务)
    # ------------------------------------------------------------------
    @staticmethod
    def extract_final_response(solution_str: str) -> str:
        if solution_str is None:
            return ""
        text = str(solution_str)
        if not text.strip():
            return ""
        if "</think>" in text:
            tail = text.rsplit("</think>", 1)[1]
            if tail.strip():
                text = tail
            else:
                text = text.strip()
        else:
            text = text.strip()
        text = re.sub(r"<\|im_end\|>\s*$", "", text)
        return text

    # ------------------------------------------------------------------
    # call_llm (委托 skill)
    # ------------------------------------------------------------------
    def call_llm(
        self,
        prompt: str,
        params: dict[str, Any],
        *,
        url_key: str = "url",
        key_key: str = "key",
        model_key: str = "model",
        default_model: str = "",
        log_prefix: str = "call_llm",
        **call_kwargs: Any,
    ) -> Tuple[Any, str]:
        return _skill_call_llm(
            prompt,
            params,
            url_key=url_key,
            key_key=key_key,
            model_key=model_key,
            default_model=default_model,
            log_prefix=log_prefix,
            **call_kwargs,
        )

    # ------------------------------------------------------------------
    # 11. call_llm_with_deadline (委托 skill, 兼容旧签名)
    #
    # skill 官方签名:
    #   call_llm_with_deadline(prompt, params, deadline_s, log_tag, *,
    #                          url_key, key_key, model_key, default_model,
    #                          **call_kwargs)
    #
    # 本方法兼容旧签名 (deadline_s 在第 2 位置的老调用):
    #   call_llm_with_deadline(prompt, deadline_s_float, log_tag_str, params=None, ...)
    # ------------------------------------------------------------------
    def call_llm_with_deadline(
        self,
        prompt: str,
        params: Optional[dict[str, Any]] = None,
        deadline_s: float = 180.0,
        log_tag: str = "call_llm_with_deadline",
        *,
        url_key: str = "url",
        key_key: str = "key",
        model_key: str = "model",
        default_model: str = "",
        **call_kwargs: Any,
    ) -> Tuple[Any, str]:
        # 兼容旧调用: 第 2 位是数字 → 视为 deadline_s
        if isinstance(params, (int, float)):
            legacy_deadline = float(params)
            legacy_log_tag = deadline_s if isinstance(deadline_s, str) else log_tag
            params = call_kwargs.pop("params", None)
            deadline_s = legacy_deadline
            log_tag = legacy_log_tag

        eff_params = params if params is not None else self.params

        return _skill_call_llm_with_deadline(
            prompt,
            eff_params,
            deadline_s,
            log_tag,
            url_key=url_key,
            key_key=key_key,
            model_key=model_key,
            default_model=default_model,
            **call_kwargs,
        )


# ==========================================================================
# to_json_str 递归转换 (业务专用)
# ==========================================================================
def _to_jsonable(obj: Any) -> Any:
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None  # noqa: N816
    if np is not None:
        if isinstance(obj, np.ndarray):
            return [_to_jsonable(x) for x in obj.tolist()]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(x) for x in obj]
    return obj
