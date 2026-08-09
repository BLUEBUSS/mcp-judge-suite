"""简易大模型 API 调用工具（随 MCP Judge 交付包内置）。

核心能力：

- ``call_api``：统一的 OpenAI 兼容 ``/chat/completions`` 调用。带重试 / 限流(429)
  退避 / 可重试 5xx & 部分 4xx / 连接&读取分离超时 / 总 deadline 兜底。
  返回 ``(parsed, raw)``——parsed 为 ``safe_json_loads`` 解析结果（失败为 None），
  raw 为模型原始文本。
- ``call_llm``：从一个 ``params`` 字典解析 url/key/model 及调用参数后转调 call_api。
- ``run_with_deadline``：线程池 deadline 守护——在独立线程执行 fn，超时则放弃后台
  线程并返回兜底值；带僵尸线程计数与线程池重建、fork 安全。
- ``call_llm_with_deadline``：``call_llm`` + ``run_with_deadline`` 的组合快捷方法。
- ``safe_json_loads``：容错解析 LLM 返回的 JSON（去思维链 / markdown 围栏 / 修复
  内部未转义引号 / 补全括号）。

依赖：仅 ``call_api`` 需要第三方库 ``requests``；其余函数仅用标准库。

环境变量（均可选）：
- ``LLM_DEADLINE_WORKERS``            deadline 线程池大小（默认 128）
- ``LLM_DEADLINE_ZOMBIE_THRESHOLD``   僵尸线程累积到该阈值时重建线程池
- ``LLM_API_CONNECT_TIMEOUT_S``       连接超时秒（默认 5）
- ``LLM_API_READ_TIMEOUT_S``          读取超时秒上限（默认 180）
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeoutError
from typing import Any, Optional, Tuple

try:  # call_api 才需要；其余能力无第三方依赖
    import requests
except ImportError:  # pragma: no cover
    requests = None

__all__ = [
    "call_api",
    "call_llm",
    "call_llm_with_deadline",
    "run_with_deadline",
    "safe_json_loads",
    "get_deadline_pool",
]


# ============================================================
# Deadline 守护线程池
# ============================================================
_DEADLINE_POOL: Optional[ThreadPoolExecutor] = None
_DEADLINE_POOL_LOCK = threading.Lock()
_DEADLINE_POOL_WORKERS = int(os.environ.get("LLM_DEADLINE_WORKERS", "128"))
_DEADLINE_POOL_ZOMBIE_THRESHOLD = max(
    8,
    int(os.environ.get("LLM_DEADLINE_ZOMBIE_THRESHOLD", str(_DEADLINE_POOL_WORKERS // 2 or 8))),
)
_DEADLINE_POOL_ZOMBIE_COUNT = 0


def _reset_deadline_pool_after_fork():
    """fork 后子进程必须丢弃父进程继承来的线程池句柄（其后台线程不会被复制）。"""
    global _DEADLINE_POOL, _DEADLINE_POOL_LOCK, _DEADLINE_POOL_ZOMBIE_COUNT
    _DEADLINE_POOL = None
    _DEADLINE_POOL_LOCK = threading.Lock()
    _DEADLINE_POOL_ZOMBIE_COUNT = 0


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_deadline_pool_after_fork)
    except Exception:
        pass


def get_deadline_pool() -> ThreadPoolExecutor:
    """按需创建 deadline 线程池，避免模块导入时预建大量线程。"""
    global _DEADLINE_POOL
    if _DEADLINE_POOL is None:
        with _DEADLINE_POOL_LOCK:
            if _DEADLINE_POOL is None:
                _DEADLINE_POOL = ThreadPoolExecutor(
                    max_workers=max(1, _DEADLINE_POOL_WORKERS),
                    thread_name_prefix="llm_deadline",
                )
    return _DEADLINE_POOL


def _maybe_rebuild_deadline_pool(reason: str):
    """当僵尸线程累积到阈值时，丢弃旧池、新建一个。"""
    global _DEADLINE_POOL, _DEADLINE_POOL_ZOMBIE_COUNT
    with _DEADLINE_POOL_LOCK:
        if _DEADLINE_POOL_ZOMBIE_COUNT < _DEADLINE_POOL_ZOMBIE_THRESHOLD:
            return
        old = _DEADLINE_POOL
        _DEADLINE_POOL = ThreadPoolExecutor(
            max_workers=max(1, _DEADLINE_POOL_WORKERS),
            thread_name_prefix="llm_deadline",
        )
        _DEADLINE_POOL_ZOMBIE_COUNT = 0
    print(
        f"[llm_api.deadline_pool] rebuild due to {reason}: "
        f"zombies>={_DEADLINE_POOL_ZOMBIE_THRESHOLD}, old_pool={old!r}",
        flush=True,
    )


def run_with_deadline(fn, deadline_s, fallback_record, log_tag, *args, **kwargs):
    """通用 deadline 守护：独立线程执行 ``fn(*args, **kwargs)``，超时返回 fallback_record。

    超时后不会杀死后台线程（Python 无法安全强杀线程），而是「放弃」它并记一次
    僵尸；僵尸累积到阈值即重建线程池，避免慢/挂请求长期占满线程池。

    Args:
        fn: 待执行的可调用对象。
        deadline_s: 截止时间（秒）。
        fallback_record: 超时 / 线程池拒绝 / fn 抛异常时返回的兜底值。
        log_tag: 日志前缀。
        *args, **kwargs: 透传给 fn。

    Returns:
        fn 的返回值；超时或失败时返回 fallback_record。
    """
    global _DEADLINE_POOL_ZOMBIE_COUNT
    try:
        fut = get_deadline_pool().submit(fn, *args, **kwargs)
    except RuntimeError as e:
        print(f"[{log_tag}] pool reject: {e}", flush=True)
        return fallback_record
    try:
        return fut.result(timeout=deadline_s)
    except _FutureTimeoutError:
        try:
            cancelled = fut.cancel()
        except Exception:
            cancelled = False
        if not cancelled:
            with _DEADLINE_POOL_LOCK:
                _DEADLINE_POOL_ZOMBIE_COUNT += 1
                _zombies = _DEADLINE_POOL_ZOMBIE_COUNT
            if _zombies >= _DEADLINE_POOL_ZOMBIE_THRESHOLD:
                _maybe_rebuild_deadline_pool(reason=f"{log_tag} timeout zombie")
        print(
            f"[{log_tag}] deadline {deadline_s}s, abandoning bg thread "
            f"(cancel={cancelled}, zombies={_DEADLINE_POOL_ZOMBIE_COUNT})",
            flush=True,
        )
        return fallback_record
    except Exception as e:
        print(f"[{log_tag}] error: {type(e).__name__}: {e}", flush=True)
        return fallback_record


# ============================================================
# LLM 返回文本的容错 JSON 解析
# ============================================================
def _fix_inner_quotes(s: str) -> str:
    """修复 JSON 字符串值内部未转义的英文双引号。"""
    result = []
    i = 0
    in_string = False
    escape_next = False
    while i < len(s):
        c = s[i]
        if escape_next:
            result.append(c)
            escape_next = False
            i += 1
            continue
        if c == "\\" and in_string:
            result.append(c)
            escape_next = True
            i += 1
            continue
        if c == '"':
            if not in_string:
                in_string = True
                result.append(c)
            else:
                rest = s[i + 1:].lstrip()
                if not rest or rest[0] in ":,}]":
                    in_string = False
                    result.append(c)
                else:
                    result.append('\\"')
                    i += 1
                    continue
        else:
            result.append(c)
        i += 1
    return "".join(result)


def safe_json_loads(content: str) -> Optional[dict]:
    """安全解析 LLM 返回的 JSON，处理思维链、markdown 包裹和多余换行。

    处理顺序：去 ``<think>...</think>`` → 直接 ``json.loads`` → 去 markdown 围栏 /
    压缩空白 / 修内部引号后重试 → 提取首个 ``{...}`` 重试 → 补齐未闭合括号重试。
    全部失败返回 None。
    """
    if not content:
        return None
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    content = re.sub(r"<think>.*\Z", "", content, flags=re.DOTALL).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        content = content.strip()
        for prefix in ["```json", "```"]:
            if content.startswith(prefix):
                content = content[len(prefix):].strip()
        if content.endswith("```"):
            content = content[:-3].strip()

        content = content.replace("\t", " ")
        content = re.sub(r"[\n\r]+[ \t]*", " ", content)
        content = re.sub(r"\s+", " ", content).strip()
        content = _fix_inner_quotes(content)

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass

            open_b = content.count("{") - content.count("}")
            open_k = content.count("[") - content.count("]")
            if open_b >= 0 and open_k >= 0:
                balanced = content + "]" * open_k + "}" * open_b
                try:
                    return json.loads(balanced)
                except json.JSONDecodeError:
                    pass
            return None


# ============================================================
# LLM HTTP 调用
# ============================================================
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
    """统一的 OpenAI 兼容 ``/chat/completions`` 调用（单条 user 消息）。

    重试策略：429 限流按 ``retry_delay * n``（封顶 60s）退避、最多 10 次；
    5xx 与可重试 4xx(408/425/449/499) 计入 ``max_retries``；其余 4xx 不重试直接返回。
    另有 ``max(30, read_timeout * max_retries + 30)`` 的总 deadline 兜底。

    Returns:
        ``(parsed, raw)``：parsed 为 ``safe_json_loads(model_answer)``（失败为 None），
        raw 为模型返回的原始文本；请求彻底失败时返回 ``(None, "")``。
    """
    if requests is None:  # pragma: no cover
        raise RuntimeError("call_api 需要第三方库 requests，请先 `pip install requests`。")

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    rate_limit_attempt = 0
    attempt = 1
    _connect_timeout_s = float(os.environ.get("LLM_API_CONNECT_TIMEOUT_S", "5"))
    _read_timeout_s = min(float(timeout), float(os.environ.get("LLM_API_READ_TIMEOUT_S", "180")))
    _total_deadline_s = max(30.0, _read_timeout_s * max(1, int(max_retries)) + 30.0)
    _start_ts = time.monotonic()
    while attempt <= max_retries and rate_limit_attempt <= 10:
        _elapsed = time.monotonic() - _start_ts
        if _elapsed >= _total_deadline_s:
            print(f"[{log_prefix}] total deadline exceeded ({_elapsed:.1f}s >= {_total_deadline_s:.1f}s), give up")
            return None, ""
        try:
            response = requests.post(
                url=url, headers=headers, json=data, timeout=(_connect_timeout_s, _read_timeout_s)
            )

            if response.status_code == 429:
                rate_limit_attempt += 1
                sleep_time = min(retry_delay * rate_limit_attempt, 60.0)
                print(f"[{log_prefix}] retry due to 429 (rate_limit_attempt={rate_limit_attempt}), sleep {sleep_time}s")
                time.sleep(sleep_time)
                continue

            if response.status_code in [500, 502, 503, 504]:
                attempt += 1
                if attempt <= max_retries:
                    time.sleep(retry_delay * attempt)
                    print(f"[{log_prefix}] retry due to server {url} error (attempt {attempt}/{max_retries})")
                    continue
                return None, ""

            _RETRYABLE_4XX = (408, 425, 449, 499)
            if response.status_code in _RETRYABLE_4XX:
                attempt += 1
                if attempt <= max_retries:
                    time.sleep(retry_delay * attempt)
                    print(
                        f"[{log_prefix}] retry due to retryable 4xx "
                        f"{response.status_code} (attempt {attempt}/{max_retries})"
                    )
                    continue
                return None, ""
            if 400 <= response.status_code < 500 and response.status_code != 429:
                _body_preview = ""
                try:
                    _body_preview = response.text[:200]
                except Exception:
                    pass
                print(f"[{log_prefix}] non-retryable client error {response.status_code}: {_body_preview}")
                return None, ""

            response.raise_for_status()
            model_answer = response.json()["choices"][0]["message"]["content"]
            if model_answer is None:
                model_answer = ""
            result = safe_json_loads(model_answer)

            if result is None:
                if len(model_answer) == 0:
                    print(
                        f"[{log_prefix}] failed to parse output: empty content, "
                        f"response_preview={str(response.json())[:500]}"
                    )
                else:
                    print(
                        f"[{log_prefix}] failed to parse output: "
                        f"len={len(model_answer)}, preview={model_answer[:500]}"
                    )
                return None, model_answer

            return result, model_answer

        except Exception as e:
            _prompt_preview = prompt if len(prompt) <= 200 else prompt[:200] + "...<truncated>"
            print(
                f"[{log_prefix}] input:{_prompt_preview} retry due to exception "
                f"(attempt {attempt}/{max_retries}): {e}"
            )
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)
            attempt += 1

    return None, ""


# ============================================================
# 便捷封装：从 params 字典解析 + deadline 守护
# ============================================================
def call_llm(
    prompt: str,
    params: dict,
    *,
    url_key: str = "url",
    key_key: str = "key",
    model_key: str = "model",
    default_model: str = "",
    log_prefix: str = "llm",
    **call_kwargs: Any,
) -> Tuple[Any, str]:
    """从 ``params`` 字典解析 url/key/model 及调用参数，统一转调 ``call_api``。

    优先读取 ``url_key`` / ``key_key`` / ``model_key``（调用方私有命名），缺失则
    fallback 到公共的 ``url`` / ``key`` / ``model``。call_api 的其余参数
    （temperature/top_p/max_tokens/timeout/max_retries/retry_delay）同样从 params
    取默认值，可用 ``call_kwargs`` 覆盖。

    Args:
        prompt: 已格式化好的提示词字符串。
        params: 参数字典（通常是 ``{**defaults, **overrides}``）。
        url_key/key_key/model_key: params 中私有 url/key/model 字段名。
        default_model: params 里找不到任何 model 时的最终兜底值。
        log_prefix: 透传给 call_api。
        **call_kwargs: 覆盖从 params 读取的默认调用参数。

    Returns:
        ``(parsed, raw)`` —— 与 call_api 相同。
    """
    url = params.get(url_key) or params.get("url", "")
    key = params.get(key_key) or params.get("key", "")
    model = params.get(model_key) or params.get("model", default_model)

    resolved = dict(
        temperature=params.get("temperature", 0.01),
        top_p=params.get("top_p", 0.95),
        max_tokens=int(params.get("max_tokens", 1024 * 8)),
        timeout=int(params.get("timeout", 120)),
        max_retries=int(params.get("max_retries", 3)),
        retry_delay=float(params.get("retry_delay", 5.0)),
    )
    resolved.update(call_kwargs)

    return call_api(prompt, url=url, key=key, model=model, log_prefix=log_prefix, **resolved)


def call_llm_with_deadline(
    prompt: str,
    params: dict,
    deadline_s: float,
    log_tag: str,
    *,
    url_key: str = "url",
    key_key: str = "key",
    model_key: str = "model",
    default_model: str = "",
    **call_kwargs: Any,
) -> Tuple[Any, str]:
    """``call_llm`` + ``run_with_deadline`` 的组合快捷方法。

    在 deadline 线程池中执行一次 ``call_llm``，超时 / 异常返回 ``(None, "")``；
    其余同 ``call_llm``。适合上层需要「无论如何都要在 deadline_s 内返回」的场景。

    Returns:
        ``(parsed, raw)`` —— 超时或异常时返回 ``(None, "")``。
    """
    def _call():
        return call_llm(
            prompt,
            params,
            url_key=url_key,
            key_key=key_key,
            model_key=model_key,
            default_model=default_model,
            log_prefix=log_tag,
            **call_kwargs,
        )

    return run_with_deadline(_call, deadline_s, (None, ""), log_tag)
