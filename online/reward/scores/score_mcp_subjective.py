"""合并的主观打分器: 一次 LLM 调用评估 mount / fluency / relevance / repeat.

有挂载时，挂载正确且 guide 三维度通过才 pass；没有挂载时，由 mount 判断
“不挂是否正确”，guide 三维度不参与门控。始终只调用一次 LLM。
"""
from __future__ import annotations

import difflib
import json
import re
from typing import Any

from ..generator import register_scorer
from ..reward import RewardScorer, ScoreResult

_GUIDE_RE = re.compile(r'<guide>([^<]*?)</guide>')
_COMP_RE = re.compile(r'<component_name>([^<]*?)</component_name>')
_PUNC_RE = re.compile(r'[\s，。、：:；;！!？?（）()【】\[\]"“”\-—…·|]')
_BRAND_RE = re.compile(
    r"(?m)^[ \t]*品牌[ \t]*[:：][ \t]*([^\r\n]*)$"
)
_TITLE_RE = re.compile(
    r"(?m)^[ \t]*商品标题[ \t]*[:：][ \t]*([^\r\n]*)$"
)
_BRAND_NORM_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
_NONLOCAL_RE = re.compile(
    r"(?:非|不是|并非)([\u4e00-\u9fff]{2,6}?)本地"
)
_LOCAL_MENTION_RE = re.compile(r"([\u4e00-\u9fff]+?)本地")

FLUENCY_THRESHOLD = 60
RELEVANCE_THRESHOLD = 60
REPEAT_OVERLAP_THRESHOLD = 0.7
REPEAT_ADJACENT_RATIO_THRESHOLD = 0.45


def _extract_guide(response: str) -> str:
    m = _GUIDE_RE.search(response)
    return m.group(1).strip() if m else ""


def _extract_component_name(response: str) -> str:
    m = _COMP_RE.search(response)
    return m.group(1).strip() if m else ""


def _norm(s: str) -> str:
    return _PUNC_RE.sub("", str(s or ""))


def _deterministic_repeat_overlap(guide: str, response: str) -> float:
    """计算 guide 与正文(guide 之前、component 之前的正文)某句的最大字面重合比例.

    弱模型对"guide 复读正文"不敏感, 用确定性字面比对兜底.
    返回 0~1: guide 与正文某句的最长公共子串 / guide 长度.
    """
    if not guide:
        return 0.0
    gn = _norm(guide)
    if len(gn) < 6:
        return 0.0
    # 取 guide 之前的正文, 去掉 component 段
    body = response
    gtag = f"<guide>{guide}</guide>"
    if gtag in body:
        body = body.split(gtag)[0]
    body = re.split(r"<component_name>", body)[0]
    best = 0.0
    for sent in re.split(r"[。！？\n]", body):
        sn = _norm(sent)
        if len(sn) < 6:
            continue
        sm = difflib.SequenceMatcher(None, gn, sn)
        match = sm.find_longest_match(0, len(gn), 0, len(sn))
        best = max(best, match.size / len(gn))
    return best


def _deterministic_adjacent_repeat_ratio(guide: str, response: str) -> float:
    """计算 guide 与紧邻其前的最后一行正文的整体字面相似度。

    人工金标把“正文刚说一遍、guide 紧接着换少量字再说一遍”判为复读，
    但允许在更早的正文中用相似措辞介绍工具。因此这里只比较相邻正文，
    避免全文搜索把正常的前后呼应误判为复读。
    """
    gn = _norm(guide)
    if len(gn) < 6:
        return 0.0
    body = response
    marker = f"<guide>{guide}</guide>"
    if marker in body:
        body = body.split(marker, 1)[0]
    else:
        body = body.split("<guide>", 1)[0]
    body = re.split(r"<component_name>", body, maxsplit=1)[0]
    lines = [_norm(line) for line in body.splitlines()]
    lines = [line for line in lines if len(line) >= 6]
    if not lines:
        return 0.0
    return difflib.SequenceMatcher(None, gn, lines[-1]).ratio()


def _component_contents(mcp_data: str, component_name: str) -> list[str]:
    """从 JSON MCP 数据中提取实际挂载组件的 component_content。"""
    try:
        payload = json.loads(mcp_data)
    except (TypeError, ValueError, json.JSONDecodeError):
        return [mcp_data] if mcp_data else []

    contents: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
            return
        if not isinstance(value, dict):
            return
        name = str(value.get("component_name", ""))
        content = value.get("component_content")
        if isinstance(content, str) and (
            not component_name or not name or name == component_name
        ):
            contents.append(content)
        for child in value.values():
            if isinstance(child, (dict, list)):
                walk(child)

    walk(payload)
    return contents


def _brand_scope_token(brand: str, scope: str) -> str:
    """返回品牌与 Guide 的稳定重合片段；没有则返回空串。"""
    brand_norm = _BRAND_NORM_RE.sub("", brand.lower())
    scope_norm = _BRAND_NORM_RE.sub("", scope.lower())
    if not brand_norm or not scope_norm:
        return ""
    match = difflib.SequenceMatcher(
        None, brand_norm, scope_norm
    ).find_longest_match(0, len(brand_norm), 0, len(scope_norm))
    token = brand_norm[match.a:match.a + match.size]
    if not token:
        return ""
    if re.search(r"[\u4e00-\u9fff]", token):
        return token if len(token) >= 2 else ""
    return token if len(token) >= 3 else ""


def _brand_matches_scope(brand: str, scope: str) -> bool:
    return bool(_brand_scope_token(brand, scope))


def _deterministic_component_brand_check(
    guide: str,
    user_query: str,
    mcp_data: str,
    component_name: str,
) -> tuple[bool, str]:
    """Guide 明确限定一个品牌时，逐件拦截混入的其他品牌。

    只在结构化品牌字段给出充分证据时生效；开放式多品牌推荐不拦截。
    """
    brands: list[str] = []
    for content in _component_contents(mcp_data, component_name):
        brands.extend(
            brand.strip()
            for brand in _BRAND_RE.findall(content)
            if brand.strip()
        )
    if len(brands) < 2:
        return True, "品牌字段不足，不启用确定性拦截"

    # 只有 Guide 明确点名品牌时才启用。Query 里的品牌可能只是知识对象，
    # 不能据此否决兼容件、别名品牌或开放式多品牌推荐。
    del user_query
    scope = guide
    matched = [
        _brand_matches_scope(brand, scope)
        for brand in brands
    ]
    if not any(matched) or all(matched):
        return True, "未发现明确的逐件品牌冲突"

    expected = next(
        brand for brand, is_match in zip(brands, matched) if is_match
    )
    anchor = _brand_scope_token(expected, scope)
    titles: list[str] = []
    for content in _component_contents(mcp_data, component_name):
        titles.extend(
            title.strip()
            for title in _TITLE_RE.findall(content)
            if title.strip()
        )
    # “榴莲”等类目词可能被上游误写进品牌字段。若锚点在每件标题
    # 中都出现，它描述的是共同品类，不是 Guide 的品牌限定。
    if anchor and titles and all(
        anchor in _BRAND_NORM_RE.sub("", title.lower())
        for title in titles
    ):
        return True, f"“{anchor}”是全部商品共有品类词，不作品牌拦截"
    offenders = list(dict.fromkeys(
        brand for brand, is_match in zip(brands, matched) if not is_match
    ))
    return (
        False,
        f"承诺品牌“{expected}”中混入其他品牌：{'、'.join(offenders)}",
    )


def _title_matches_guide(title: str, guide: str) -> bool:
    title_norm = _BRAND_NORM_RE.sub("", title.lower())
    guide_norm = _BRAND_NORM_RE.sub("", guide.lower())
    if not title_norm or not guide_norm:
        return False
    match = difflib.SequenceMatcher(
        None, title_norm, guide_norm
    ).find_longest_match(0, len(title_norm), 0, len(guide_norm))
    token = title_norm[match.a:match.a + match.size]
    if re.search(r"[\u4e00-\u9fff]", token):
        return len(token) >= 3
    return len(token) >= 4


def _deterministic_component_title_check(
    guide: str,
    mcp_data: str,
    component_name: str,
) -> tuple[bool, str]:
    """Guide 点名具体商品对象时，拦截列表中明显不同的商品标题。"""
    titles: list[str] = []
    for content in _component_contents(mcp_data, component_name):
        titles.extend(
            title.strip()
            for title in _TITLE_RE.findall(content)
            if title.strip()
        )
    if len(titles) < 2:
        return True, "商品标题不足，不启用确定性拦截"
    matched = [_title_matches_guide(title, guide) for title in titles]
    if not any(matched) or all(matched):
        return True, "未发现明确的逐件商品标题冲突"
    offenders = [
        title for title, is_match in zip(titles, matched) if not is_match
    ]
    return False, f"Guide 点名的商品中混入：{'；'.join(offenders)}"


def _deterministic_query_region_check(
    user_query: str,
    response: str,
) -> tuple[bool, str]:
    """Query 要地域厂家时，拦截正文明确承认“非该地本地”的组件。"""
    if not any(word in user_query for word in ("厂家", "生产商", "本地")):
        return True, "Query 未提出地域商家硬约束"
    for region in _NONLOCAL_RE.findall(response):
        if region in user_query:
            return False, f"Query 要“{region}”商家，回复明确说明非{region}本地"
    if "外地" in response:
        for prefix in _LOCAL_MENTION_RE.findall(response):
            candidates = [
                prefix[-size:]
                for size in range(2, min(6, len(prefix)) + 1)
                if prefix[-size:] in user_query
            ]
            if candidates:
                region = max(candidates, key=len)
                return (
                    False,
                    f"Query 要“{region}”商家，回复改为推荐外地厂家",
                )
    return True, "未发现回复自证违反 Query 地域约束"


@register_scorer("MCPSubjectiveScorer")
class MCPSubjectiveScorer(RewardScorer):
    """一次调用评估三维度, 全部通过才 pass."""

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params=params)
        tpl = self.params.get("prompt_template", "")
        if not tpl:
            raise ValueError("prompt_template 必填")
        self.prompt_template: str = self.load_prompt_template(tpl)
        self.deadline_s: float = float(self.params.get("deadline_s", 180.0))
        self.fluency_threshold: float = float(
            self.params.get("fluency_threshold", FLUENCY_THRESHOLD))
        self.relevance_threshold: float = float(
            self.params.get("relevance_threshold", RELEVANCE_THRESHOLD))
        self.repeat_overlap_threshold: float = float(
            self.params.get("repeat_overlap_threshold",
                            REPEAT_OVERLAP_THRESHOLD))
        self.repeat_adjacent_ratio_threshold: float = float(
            self.params.get(
                "repeat_adjacent_ratio_threshold",
                REPEAT_ADJACENT_RATIO_THRESHOLD,
            )
        )

    @staticmethod
    def _num(v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return v != 0
        if isinstance(v, str):
            return v.strip().lower() in {"true", "1", "yes", "pass", "通过"}
        return False

    def score(
        self,
        response: str,
        input_extra_info: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> ScoreResult:
        del kwargs
        resp_str = self.preprocess_response(response or "")
        guide = _extract_guide(resp_str)
        component_name = _extract_component_name(resp_str)
        actual_mount = bool(component_name)

        user_query = str(input_extra_info.get("user_query", ""))
        mcp_data = str(input_extra_info.get("mcp_data", ""))
        prompt = self.prompt_template
        prompt = prompt.replace("{query}", user_query)
        prompt = prompt.replace("{result}", resp_str)
        prompt = prompt.replace("{mcp}", mcp_data)
        prompt = prompt.replace("{guide}", guide)
        prompt = prompt.replace("{component_name}", component_name)

        judge, raw = self.call_llm_with_deadline(
            prompt,
            deadline_s=self.deadline_s,
            log_tag="DimScore/subjective",
            params=self.params,
            url_key="mcp_judge_url",
            key_key="mcp_judge_key",
            model_key="mcp_judge_model",
            enable_thinking=bool(self.params.get("enable_thinking", False)),
        )
        if not isinstance(judge, dict) and raw:
            judge = self.fallback_parse_json(raw) or self.safe_json_loads(raw)

        if not isinstance(judge, dict):
            return ScoreResult(
                scores={"score": 0.0},
                extra_info={
                    "_error": "reward model returned no parseable json",
                    "raw_last": (raw or "")[:2000],
                },
            )

        fl = judge.get("fluency") or {}
        rel = judge.get("relevance") or {}
        rep = judge.get("repeat") or {}
        mount = judge.get("mount") or {}

        mount_contract_valid = isinstance(mount, dict) and "should_mount" in mount
        mount_model_pass = self._bool(mount.get("pass", False))
        should_mount = self._bool(mount.get("should_mount", False))
        # 弱模型常出现 pass 与 reason/should_mount 自相矛盾。actual_mount 是
        # 代码可确定的事实，因此最终挂载结论只由二者是否一致决定。
        mount_pass = mount_contract_valid and should_mount == actual_mount

        fluency_score = self._num(fl.get("score", 0))
        relevance_score = self._num(rel.get("score", 0))
        item_checks = rel.get("item_checks")
        repeat_count = rep.get("count", 0)
        try:
            repeat_count = int(repeat_count)
        except (TypeError, ValueError):
            repeat_count = 0

        fluency_pass = fluency_score >= self.fluency_threshold
        relevance_pass = relevance_score >= self.relevance_threshold
        repeat_pass = repeat_count == 0

        # 确定性兜底:
        # 1) guide 与正文任一句近乎逐字重合；
        # 2) guide 紧邻上一行且整体高度相似。
        repeat_overlap = _deterministic_repeat_overlap(guide, resp_str)
        repeat_adjacent_ratio = _deterministic_adjacent_repeat_ratio(
            guide, resp_str
        )
        det_repeat = (
            repeat_overlap >= self.repeat_overlap_threshold
            or repeat_adjacent_ratio >= self.repeat_adjacent_ratio_threshold
        )
        if det_repeat and repeat_pass:
            repeat_pass = False
            repeat_count = 1

        component_brand_pass = True
        component_brand_reason = "未启用确定性品牌拦截"
        if actual_mount and bool(self.params.get("component_brand_guard", True)):
            component_brand_pass, component_brand_reason = (
                _deterministic_component_brand_check(
                    guide,
                    user_query,
                    mcp_data,
                    component_name,
                )
            )
        if not component_brand_pass:
            relevance_pass = False

        component_title_pass = True
        component_title_reason = "未启用确定性商品标题拦截"
        if actual_mount and bool(self.params.get("component_title_guard", False)):
            component_title_pass, component_title_reason = (
                _deterministic_component_title_check(
                    guide,
                    mcp_data,
                    component_name,
                )
            )
        if not component_title_pass:
            relevance_pass = False

        failed_item_checks: list[str] = []
        if isinstance(item_checks, list):
            for item in item_checks:
                if (
                    isinstance(item, dict)
                    and "match" in item
                    and not self._bool(item.get("match"))
                ):
                    item_id = item.get("item", "?")
                    reason = str(item.get("reason", "")).strip()
                    failed_item_checks.append(
                        f"第{item_id}件{f'：{reason}' if reason else ''}"
                    )
        component_item_checks_pass = not failed_item_checks
        component_item_checks_reason = (
            "逐件核对均通过或模型未返回逐件冲突"
            if component_item_checks_pass
            else "；".join(failed_item_checks)
        )
        item_checks_are_blocking = bool(
            self.params.get("item_checks_are_blocking", False)
        )
        if not component_item_checks_pass and item_checks_are_blocking:
            relevance_pass = False

        component_region_pass, component_region_reason = (
            _deterministic_query_region_check(user_query, resp_str)
        )
        if not component_region_pass:
            relevance_pass = False

        repeat_is_blocking = bool(self.params.get("repeat_is_blocking", True))
        guide_pass = (
            fluency_pass
            and relevance_pass
            and (repeat_pass or not repeat_is_blocking)
        )
        # 没有实际挂载时不存在 guide 质量问题；此时只判断“不挂是否正确”。
        all_pass = mount_pass and (guide_pass if actual_mount else True)

        fails = []
        if not mount_pass:
            fails.append("mount=fail")
        if actual_mount and not fluency_pass:
            fails.append(f"fluency={fluency_score:.0f}")
        if actual_mount and not relevance_pass:
            tag = f"relevance={relevance_score:.0f}"
            if not component_brand_pass:
                tag += "(逐件品牌不匹配)"
            elif not component_title_pass:
                tag += "(逐件商品不匹配)"
            elif not component_item_checks_pass and item_checks_are_blocking:
                tag += "(逐件内容不匹配)"
            elif not component_region_pass:
                tag += "(地域不匹配)"
            fails.append(tag)
        if actual_mount and not repeat_pass and repeat_is_blocking:
            tag = f"repeat={repeat_count}"
            if det_repeat:
                tag += (
                    f"(全文重合{repeat_overlap:.0%},"
                    f"相邻相似{repeat_adjacent_ratio:.0%})"
                )
            fails.append(tag)

        return ScoreResult(
            scores={"score": 1.0 if all_pass else 0.0},
            extra_info={
                "used_model": self.params.get("mcp_judge_model", ""),
                "pass": all_pass,
                "reason": "; ".join(fails) if fails else "挂载决策与guide均通过",
                "actual_mount": actual_mount,
                "mount_pass": mount_pass,
                "mount_model_pass": mount_model_pass,
                "mount_contract_valid": mount_contract_valid,
                "should_mount": should_mount,
                "mount_reason": str(mount.get("reason", "")),
                "fluency_score": fluency_score,
                "fluency_reason": str(fl.get("reason", "")),
                "relevance_score": relevance_score,
                "relevance_reason": str(rel.get("reason", "")),
                "component_brand_pass": component_brand_pass,
                "component_brand_reason": component_brand_reason,
                "component_title_pass": component_title_pass,
                "component_title_reason": component_title_reason,
                "component_item_checks_pass": component_item_checks_pass,
                "component_item_checks_reason": component_item_checks_reason,
                "item_checks_are_blocking": item_checks_are_blocking,
                "component_region_pass": component_region_pass,
                "component_region_reason": component_region_reason,
                "repeat_count": repeat_count,
                "repeat_reason": str(rep.get("reason", "")),
                "repeat_overlap": round(repeat_overlap, 3),
                "repeat_adjacent_ratio": round(repeat_adjacent_ratio, 3),
                "repeat_is_blocking": repeat_is_blocking,
                "judge_raw": (raw or "")[:4000],
            },
        )
