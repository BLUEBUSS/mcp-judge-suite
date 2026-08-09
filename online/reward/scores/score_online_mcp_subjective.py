"""在线场景 MCP 的 Guide、相关性和复读主观评分。"""
from __future__ import annotations

import difflib
import json
import re
from typing import Any

from ..generator import register_scorer
from ..reward import RewardScorer, ScoreResult
from .score_mcp_subjective import (
    _deterministic_component_brand_check,
    _deterministic_component_title_check,
    _deterministic_query_region_check,
)
from .score_online_mcp_format import extract_online_mounts

_PUNC_RE = re.compile(r"[\s，。、：:；;！!？?（）()【】\[\]\"“”\-—…·|*#]")
_BRAND_LINE_RE = re.compile(r"(?m)^[ \t]*品牌[ \t]*[:：][ \t]*([^\r\n]*)$")
_GENERIC_BRANDS = {"", "无", "无品牌", "其他", "其它", "未知", "l"}


def _norm(value: str) -> str:
    return _PUNC_RE.sub("", str(value or ""))


def _body_before_guide(response: str, guide: str, marker: str) -> str:
    marker_index = response.find(marker)
    prefix = response[:marker_index] if marker_index >= 0 else response
    guide_index = prefix.rfind(guide)
    return prefix[:guide_index] if guide_index >= 0 else prefix


def _online_adjacent_repeat_ratio(
    guide: str,
    response: str,
    marker: str,
) -> float:
    """Guide 与其前一条正文行的整体字面相似度。"""
    guide_norm = _norm(guide)
    if len(guide_norm) < 6:
        return 0.0
    body = _body_before_guide(response, guide, marker)
    lines = [_norm(line) for line in body.splitlines() if len(_norm(line)) >= 6]
    if not lines:
        return 0.0
    return difflib.SequenceMatcher(None, guide_norm, lines[-1]).ratio()


def _online_repeat_overlap(guide: str, response: str, marker: str) -> float:
    guide_norm = _norm(guide)
    if len(guide_norm) < 6:
        return 0.0
    body = _body_before_guide(response, guide, marker)
    best = 0.0
    for sentence in re.split(r"[。！？\n]", body):
        sentence_norm = _norm(sentence)
        if len(sentence_norm) < 6:
            continue
        match = difflib.SequenceMatcher(
            None, guide_norm, sentence_norm
        ).find_longest_match(0, len(guide_norm), 0, len(sentence_norm))
        best = max(best, match.size / len(guide_norm))
    return best


def _legacy_mcp_data(candidates: list[dict[str, Any]]) -> str:
    """把在线候选投影为近线确定性逐件检查所需的最小结构。"""
    payload = [
        {
            "component_name": str(item.get("source") or item.get("id") or ""),
            "component_content": str(item.get("content") or ""),
        }
        for item in candidates
    ]
    return json.dumps(payload, ensure_ascii=False)


def _guide_explicitly_limits_brand(
    guide: str,
    candidates: list[dict[str, Any]],
) -> bool:
    """仅在 Guide 真正点名品牌时启用确定性逐品牌拦截。

    “例如某品牌”属于举例，不构成排他承诺；“品牌商品/品牌选择”等泛词
    也不能把上游的“无品牌”字段误当作限定。
    """
    brands: list[str] = []
    for candidate in candidates:
        content = str(candidate.get("content") or "")
        brands.extend(
            brand.strip()
            for brand in _BRAND_LINE_RE.findall(content)
            if brand.strip() not in _GENERIC_BRANDS
        )
    for brand in dict.fromkeys(brands):
        for match in re.finditer(re.escape(brand), guide, re.I):
            prefix = guide[max(0, match.start() - 4):match.start()]
            if re.search(r"(?:例如|比如|譬如|如|像)\s*$", prefix):
                continue
            return True
    return False


@register_scorer("OnlineMCPSubjectiveScorer")
class OnlineMCPSubjectiveScorer(RewardScorer):
    """一次 LLM 调用评估在线 Guide 的三项质量。"""

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params=params)
        template = self.params.get("prompt_template", "")
        if not template:
            raise ValueError("prompt_template 必填")
        self.prompt_template = self.load_prompt_template(template)
        self.deadline_s = float(self.params.get("deadline_s", 180.0))
        self.fluency_threshold = float(
            self.params.get("fluency_threshold", 60)
        )
        self.relevance_threshold = float(
            self.params.get("relevance_threshold", 55)
        )
        self.repeat_overlap_threshold = float(
            self.params.get("repeat_overlap_threshold", 0.7)
        )
        self.repeat_adjacent_ratio_threshold = float(
            self.params.get("repeat_adjacent_ratio_threshold", 0.45)
        )

    @staticmethod
    def _num(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {
                "true", "1", "yes", "pass", "通过",
            }
        return False

    def score(
        self,
        response: str,
        input_extra_info: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> ScoreResult:
        del kwargs
        response = self.preprocess_response(response or "")
        raw_candidates = input_extra_info.get("mcp_candidates", [])
        if raw_candidates is None:
            candidates: list[dict[str, Any]] = []
        elif hasattr(raw_candidates, "tolist"):
            candidates = list(raw_candidates.tolist())
        elif isinstance(raw_candidates, dict):
            candidates = [raw_candidates]
        else:
            candidates = list(raw_candidates)
        mounts = extract_online_mounts(response)

        if not candidates and not mounts:
            return ScoreResult(
                scores={"score": 1.0},
                extra_info={
                    "pass": True,
                    "skipped": True,
                    "reason": "无候选且无挂载，主观Guide维度不适用",
                },
            )
        if not mounts or any(not mount["guide"] for mount in mounts):
            return ScoreResult(
                scores={"score": 0.0},
                extra_info={
                    "pass": False,
                    "skipped": True,
                    "reason": "格式前置条件不满足，无法评估在线Guide",
                    "mounts": mounts,
                },
            )

        user_query = str(input_extra_info.get("user_query", ""))
        guide_mapping = [
            f"{mount['id']}: {mount['guide']}"
            for mount in mounts
        ]
        guide = "\n".join(mount["guide"] for mount in mounts)
        prompt = self.prompt_template
        replacements = {
            "{query}": user_query,
            "{result}": response,
            "{mcp}": json.dumps(candidates, ensure_ascii=False),
            "{guide}": "\n".join(guide_mapping),
            "{marker}": "、".join(mount["raw"] for mount in mounts),
        }
        for key, value in replacements.items():
            prompt = prompt.replace(key, value)

        judge: Any = None
        raw = ""
        for attempt in range(2):
            call_prompt = prompt
            if attempt:
                call_prompt += (
                    "\n\n上一次输出不是完整合法 JSON。请压缩 reason，"
                    "严格按 Output Format 重新输出完整 JSON。"
                )
            judge, raw = self.call_llm_with_deadline(
                call_prompt,
                deadline_s=self.deadline_s,
                log_tag=f"OnlineMCP/subjective#{attempt + 1}",
                params=self.params,
                url_key="mcp_judge_url",
                key_key="mcp_judge_key",
                model_key="mcp_judge_model",
                enable_thinking=bool(
                    self.params.get("enable_thinking", False)
                ),
            )
            if not isinstance(judge, dict) and raw:
                judge = (
                    self.fallback_parse_json(raw)
                    or self.safe_json_loads(raw)
                )
            if isinstance(judge, dict):
                break
        if not isinstance(judge, dict):
            return ScoreResult(
                scores={"score": 0.0},
                extra_info={
                    "_error": "reward model returned no parseable json",
                    "raw_last": (raw or "")[:2000],
                },
            )

        fluency = judge.get("fluency") or {}
        relevance = judge.get("relevance") or {}
        repeat = judge.get("repeat") or {}
        fluency_score = self._num(fluency.get("score", 0))
        relevance_score = self._num(relevance.get("score", 0))
        try:
            repeat_count = int(repeat.get("count", 0))
        except (TypeError, ValueError):
            repeat_count = 0

        fluency_pass = fluency_score >= self.fluency_threshold
        relevance_pass = relevance_score >= self.relevance_threshold
        repeat_pass = repeat_count == 0

        overlap = max(
            _online_repeat_overlap(
                mount["guide"], response, mount["raw"]
            )
            for mount in mounts
        )
        adjacent = max(
            _online_adjacent_repeat_ratio(
                mount["guide"], response, mount["raw"]
            )
            for mount in mounts
        )
        deterministic_repeat = (
            overlap >= self.repeat_overlap_threshold
            or adjacent >= self.repeat_adjacent_ratio_threshold
        )
        if deterministic_repeat and repeat_pass:
            repeat_count = 1
            repeat_pass = False

        legacy_mcp_data = _legacy_mcp_data(candidates)
        component_brand_pass = True
        component_brand_reason = "未启用确定性品牌拦截"
        brand_guard_enabled = bool(
            self.params.get("component_brand_guard", True)
        )
        brand_scope_explicit = _guide_explicitly_limits_brand(
            guide, candidates
        )
        if brand_guard_enabled and brand_scope_explicit:
            component_brand_pass, component_brand_reason = (
                _deterministic_component_brand_check(
                    guide,
                    user_query,
                    legacy_mcp_data,
                    "",
                )
            )
        elif brand_guard_enabled:
            component_brand_reason = "Guide未明确限定具体品牌，不启用逐品牌拦截"
        if not component_brand_pass:
            relevance_pass = False

        component_title_pass = True
        component_title_reason = "未启用确定性商品标题拦截"
        if bool(self.params.get("component_title_guard", False)):
            component_title_pass, component_title_reason = (
                _deterministic_component_title_check(
                    guide,
                    legacy_mcp_data,
                    "",
                )
            )
        if not component_title_pass:
            relevance_pass = False

        component_region_pass, component_region_reason = (
            _deterministic_query_region_check(user_query, response)
        )
        if not component_region_pass:
            relevance_pass = False

        item_checks = relevance.get("item_checks")
        failed_items: list[str] = []
        if isinstance(item_checks, list):
            for item in item_checks:
                if (
                    isinstance(item, dict)
                    and "match" in item
                    and not self._bool(item.get("match"))
                ):
                    failed_items.append(
                        f"第{item.get('item', '?')}件："
                        f"{str(item.get('reason', '')).strip()}"
                    )
        item_checks_pass = not failed_items
        item_checks_are_blocking = bool(
            self.params.get("item_checks_are_blocking", False)
        )
        if not item_checks_pass and item_checks_are_blocking:
            relevance_pass = False

        repeat_is_blocking = bool(
            self.params.get("repeat_is_blocking", True)
        )
        passed = (
            fluency_pass
            and relevance_pass
            and (repeat_pass or not repeat_is_blocking)
        )
        failures: list[str] = []
        if not fluency_pass:
            failures.append(f"fluency={fluency_score:.0f}")
        if not relevance_pass:
            failures.append(f"relevance={relevance_score:.0f}")
        if not repeat_pass and repeat_is_blocking:
            failures.append(f"repeat={repeat_count}")

        return ScoreResult(
            scores={"score": 1.0 if passed else 0.0},
            extra_info={
                "used_model": self.params.get("mcp_judge_model", ""),
                "pass": passed,
                "skipped": False,
                "reason": "; ".join(failures) if failures else "Guide三维度均通过",
                "guide": guide,
                "mounted_ids": [mount["id"] for mount in mounts],
                "fluency_score": fluency_score,
                "fluency_reason": str(fluency.get("reason", "")),
                "relevance_score": relevance_score,
                "relevance_reason": str(relevance.get("reason", "")),
                "repeat_count": repeat_count,
                "repeat_reason": str(repeat.get("reason", "")),
                "repeat_overlap": round(overlap, 3),
                "repeat_adjacent_ratio": round(adjacent, 3),
                "repeat_is_blocking": repeat_is_blocking,
                "component_brand_pass": component_brand_pass,
                "component_brand_reason": component_brand_reason,
                "component_title_pass": component_title_pass,
                "component_title_reason": component_title_reason,
                "component_region_pass": component_region_pass,
                "component_region_reason": component_region_reason,
                "component_item_checks_pass": item_checks_pass,
                "component_item_checks_reason": (
                    "逐件核对均通过或模型未返回冲突"
                    if item_checks_pass
                    else "；".join(failed_items)
                ),
                "judge_raw": (raw or "")[:4000],
            },
        )
