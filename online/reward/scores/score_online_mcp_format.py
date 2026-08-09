"""在线场景 MCP 标记与 Guide 的确定性格式检查。"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from ..generator import register_scorer
from ..reward import RewardScorer, ScoreResult

CAT_OK = "合规"
CAT_MISSING = "漏挂候选MCP"
CAT_UNEXPECTED = "无候选却挂载MCP"
CAT_UNKNOWN = "挂载未知MCP编号"
CAT_DUPLICATE = "同一MCP重复挂载"
CAT_GUIDE_MISSING = "MCP前缺少自然引导语"
CAT_NONSTANDARD = "MCP标记格式非标准"

_MARKER_RE = re.compile(r"\[(MCP[-_]\d+)\]", re.I)
_FENCED_CODE_RE = re.compile(
    r"(?ms)^[ \t]*(`{3,}|~{3,})[^\r\n]*\n.*?^[ \t]*\1[ \t]*$"
)
_INLINE_GUIDE_RE = re.compile(r"[^。！？\n]{4,}[：:]\s*$")
_GUIDE_CUE_RE = re.compile(
    r"(?:以下(?:是|为)?|如下(?:方)?|下方|这里|供参考|可参考)"
)

_SEVERITY = {
    CAT_MISSING: 10,
    CAT_UNEXPECTED: 20,
    CAT_UNKNOWN: 30,
    CAT_NONSTANDARD: 40,
    CAT_GUIDE_MISSING: 50,
    CAT_DUPLICATE: 60,
}


def _canonical_id(value: str) -> str:
    number = re.search(r"\d+", value)
    return f"MCP_{number.group(0)}" if number else value.upper()


def _mask_fenced_code(response: str) -> str:
    return _FENCED_CODE_RE.sub(
        lambda match: " " * len(match.group(0)),
        response,
    )


def _previous_nonempty_line(response: str, line_start: int) -> str:
    prefix = response[:line_start]
    for line in reversed(prefix.splitlines()):
        if line.strip():
            return line.strip()
    return ""


def _extract_inline_guide(prefix: str) -> str:
    prefix = prefix.strip()
    cues = list(_GUIDE_CUE_RE.finditer(prefix))
    if cues:
        return prefix[cues[-1].start():].strip()
    sentence = re.split(r"[。！？]", prefix)[-1].strip()
    return sentence if _INLINE_GUIDE_RE.fullmatch(sentence) else ""


def extract_online_mounts(response: str) -> list[dict[str, Any]]:
    """提取真实卡片标记及其前置 Guide。

    独立成行的标记取上一条非空文本行作为 Guide。同一行只在标记前是
    以冒号收尾的完整引导子句时接受；正文或 citation 后直接插标记不算
    Guide。
    """
    response = str(response or "")
    masked = _mask_fenced_code(response)
    counts: Counter[str] = Counter()
    mounts: list[dict[str, Any]] = []

    for match in _MARKER_RE.finditer(masked):
        raw = response[match.start():match.end()]
        marker_id = _canonical_id(match.group(1))
        counts[marker_id] += 1

        line_start = response.rfind("\n", 0, match.start()) + 1
        line_end = response.find("\n", match.end())
        if line_end < 0:
            line_end = len(response)
        line = response[line_start:line_end]
        standalone = line.strip() == raw

        if standalone:
            guide = _previous_nonempty_line(response, line_start)
        else:
            same_line_prefix = response[line_start:match.start()].strip()
            guide = _extract_inline_guide(same_line_prefix)

        mounts.append(
            {
                "id": marker_id,
                "raw": raw,
                "guide": guide,
                "standalone": standalone,
                "occurrence": counts[marker_id],
            }
        )
    return mounts


def classify_online(
    response: str,
    *,
    candidate_ids: list[str] | tuple[str, ...] | set[str],
) -> tuple[str, list[str], list[dict[str, Any]]]:
    candidates = [_canonical_id(str(value)) for value in candidate_ids if value]
    candidate_set = set(candidates)
    mounts = extract_online_mounts(response)
    used = [mount["id"] for mount in mounts]
    used_set = set(used)
    issues: list[str] = []

    if mounts and not candidate_set:
        issues.append(CAT_UNEXPECTED)
    elif used_set - candidate_set:
        issues.append(CAT_UNKNOWN)
    if candidate_set - used_set:
        issues.append(CAT_MISSING)
    if any(count > 1 for count in Counter(used).values()):
        issues.append(CAT_DUPLICATE)
    if any(mount["raw"] != f"[{mount['id']}]" for mount in mounts):
        issues.append(CAT_NONSTANDARD)
    if any(not mount["guide"] for mount in mounts):
        issues.append(CAT_GUIDE_MISSING)

    if not issues:
        return CAT_OK, [CAT_OK], mounts
    primary = max(issues, key=lambda item: _SEVERITY[item])
    return primary, issues, mounts


@register_scorer("OnlineMCPFormatScorer")
class OnlineMCPFormatScorer(RewardScorer):
    """候选编号、实际标记和在线 Guide 的硬规则打分器。"""

    def score(
        self,
        response: str,
        input_extra_info: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> ScoreResult:
        del kwargs
        raw_candidate_ids = input_extra_info.get("candidate_ids", [])
        if raw_candidate_ids is None:
            candidate_ids: list[str] = []
        elif hasattr(raw_candidate_ids, "tolist"):
            candidate_ids = list(raw_candidate_ids.tolist())
        elif isinstance(raw_candidate_ids, str):
            candidate_ids = [raw_candidate_ids]
        else:
            candidate_ids = list(raw_candidate_ids)
        primary, issues, mounts = classify_online(
            self.preprocess_response(response or ""),
            candidate_ids=candidate_ids,
        )
        blocking = [issue for issue in issues if issue != CAT_OK]
        passed = not blocking
        return ScoreResult(
            scores={
                "score": 1.0 if passed else 0.0,
                "candidate_count": float(len(candidate_ids)),
                "mount_count": float(len(mounts)),
            },
            extra_info={
                "pass": passed,
                "primary_cat": primary,
                "all_issues": issues,
                "blocking_issues": blocking,
                "candidate_ids": list(candidate_ids),
                "mounted_ids": [mount["id"] for mount in mounts],
                "mounts": mounts,
                "reason": "；".join(blocking) if blocking else CAT_OK,
            },
        )
