"""MCP 智能组件挂载格式检测 (客观打分器).

判定逻辑迁移自 Task427/脚本/check_component_format.py, 保持规则完全一致:
  ①漏挂 ②有component无guide ③有guide无component ④合规 ⑤未单独成行
  ⑥未正确相邻配对 ⑦内容为空 ⑧组件名重复 ⑨挂载不在小标题末行
  ⑩挂载放在标题行内 ⑪response无小标题 ⑫组件不在白名单 ⑬白名单未挂载
  ⑭组件名含非英文字符

score = 1.0 iff 没有阻断性问题; 否则 0.0.
可通过 scorer params 或逐条 kwargs 放宽纯布局规则，kwargs 优先级更高。

kwargs 支持:
  input_whitelist: list[str]  显式指定输入白名单; 缺省从 extra_info.mcp_data 解析
  strict_line:      bool      默认 True; False 时把 ⑤ 视为非阻断问题
  strict_placement: bool      默认 True; False 时把 ⑨ 视为非阻断问题
  strict_unique:    bool      默认 True; False 时把 ⑧ 视为非阻断问题
  require_mount:    bool      默认 True; False 时把 ①/⑬ 交给主观 Judge 判断
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..generator import register_scorer
from ..reward import RewardScorer, ScoreResult


# ==========================================================================
# 正则 (与 Task427 保持一致)
# ==========================================================================
PAT_PAIR = re.compile(
    r"<guide>([^<\n]*?)</guide><component_name>([^<\n]*?)</component_name>"
)
PAT_LINE = re.compile(
    r"(?m)^[ \t]*<guide>([^<\n]*?)</guide><component_name>"
    r"([^<\n]*?)</component_name>[ \t]*$"
)
PAT_COMP_NAME = re.compile(r"<component_name>([^<\n]*?)</component_name>")
PAT_GUIDE = re.compile(r"<guide>([^<\n]*?)</guide>")
PAT_HEADING = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+.+$")
PAT_MOUNT_LINE_ONLY = re.compile(
    r"^[ \t]*<guide>([^<\n]*?)</guide><component_name>"
    r"([^<\n]*?)</component_name>[ \t]*$"
)
PAT_SETEXT_UNDERLINE = re.compile(r"^[ \t]{0,3}(=+|-+)[ \t]*$")
PAT_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
PAT_META_LINE = re.compile(
    r"^[ \t]*(?:"
    r"<[A-Za-z_][A-Za-z0-9_:.-]*\b[^>]*/\s*>"
    r"|<[A-Za-z_][A-Za-z0-9_:.-]*\b[^>]*>[^<]*</[A-Za-z_][A-Za-z0-9_:.-]*\s*>"
    r")(?:[ \t]*(?:"
    r"<[A-Za-z_][A-Za-z0-9_:.-]*\b[^>]*/\s*>"
    r"|<[A-Za-z_][A-Za-z0-9_:.-]*\b[^>]*>[^<]*</[A-Za-z_][A-Za-z0-9_:.-]*\s*>"
    r"))*[ \t]*$"
)
PAT_VALID_COMP_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")

# ==========================================================================
# 分类常量
# ==========================================================================
CAT_OK = "④合规"
CAT_MISS = "①漏挂"
CAT_NO_GUIDE = "②有component无guide"
CAT_NO_COMP = "③有guide无component"
CAT_NOT_LINE = "⑤相邻配对但未单独成行"
CAT_BAD_PAIR = "⑥都有但未正确相邻配对"
CAT_EMPTY = "⑦guide或component内容为空"
CAT_DUP = "⑧同一component_name重复出现"
CAT_NOT_LAST = "⑨挂载不在小标题末行"
CAT_ON_HEADING = "⑩挂载放在了标题行内"
CAT_NO_HEAD = "⑪response无小标题"
CAT_UNKNOWN_COMP = "⑫response组件不在输入白名单中"
CAT_UNMOUNTED_ALLOWED = "⑬输入白名单组件未被挂载"
CAT_NON_ASCII_NAME = "⑭组件名含非英文字符"

ALL_CATS = [
    CAT_OK, CAT_NOT_LINE, CAT_NO_GUIDE, CAT_NO_COMP, CAT_BAD_PAIR,
    CAT_EMPTY, CAT_DUP, CAT_NOT_LAST, CAT_ON_HEADING, CAT_NO_HEAD,
    CAT_NON_ASCII_NAME, CAT_UNKNOWN_COMP, CAT_UNMOUNTED_ALLOWED, CAT_MISS,
]


# ==========================================================================
# helper
# ==========================================================================
def _mask_code_fences(lines: list[str]) -> list[bool]:
    inside = [False] * len(lines)
    fence_char: str | None = None
    fence_len = 0
    for i, ln in enumerate(lines):
        m = PAT_FENCE.match(ln)
        if m:
            marker = m.group(1)
            ch = marker[0]
            ln_len = len(marker)
            if fence_char is None:
                fence_char = ch
                fence_len = ln_len
                inside[i] = False
                continue
            if ch == fence_char and ln_len >= fence_len:
                fence_char = None
                fence_len = 0
                inside[i] = False
                continue
            inside[i] = True
            continue
        inside[i] = fence_char is not None
    return inside


def _strip_code_fences(resp: str) -> str:
    lines = resp.splitlines()
    mask = _mask_code_fences(lines)
    out: list[str] = []
    for i, ln in enumerate(lines):
        if mask[i] or PAT_FENCE.match(ln):
            out.append("")
        else:
            out.append(re.sub(r"`[^`\n]*`", "", ln))
    return "\n".join(out)


def _split_sections(resp: str):
    lines = resp.splitlines()
    in_code = _mask_code_fences(lines)
    sections = []
    cur_head = None
    cur_body: list[str] = []
    cur_mask: list[bool] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if in_code[i]:
            cur_body.append(ln)
            cur_mask.append(True)
            i += 1
            continue
        if PAT_HEADING.match(ln):
            sections.append((cur_head, cur_body, cur_mask))
            cur_head = ln
            cur_body = []
            cur_mask = []
            i += 1
            continue
        if (
            i + 1 < n
            and ln.strip()
            and not in_code[i + 1]
            and PAT_SETEXT_UNDERLINE.match(lines[i + 1])
        ):
            sections.append((cur_head, cur_body, cur_mask))
            cur_head = ln + "\n" + lines[i + 1]
            cur_body = []
            cur_mask = []
            i += 2
            continue
        cur_body.append(ln)
        cur_mask.append(False)
        i += 1
    sections.append((cur_head, cur_body, cur_mask))
    return sections


def _section_has_mount(body_lines: list[str], mask: list[bool]) -> list[int]:
    return [i for i, ln in enumerate(body_lines)
            if PAT_MOUNT_LINE_ONLY.match(ln) and not mask[i]]


def check_placement(resp: str) -> tuple[bool, bool, bool]:
    sections = _split_sections(resp)
    has_heading = any(h is not None for h, _, _ in sections)
    bad_last = False
    mount_on_heading = False
    any_valid_mount = False
    for head, _body, _mask in sections:
        if head and PAT_PAIR.search(head):
            mount_on_heading = True
            break
    for head, body, mask in sections:
        mount_idxs = _section_has_mount(body, mask)
        if not mount_idxs:
            continue
        any_valid_mount = True
        if has_heading and head is None:
            bad_last = True
        mount_set = set(mount_idxs)
        non_empty = [
            i for i, ln in enumerate(body)
            if ln.strip() and not mask[i]
            and (i in mount_set or not PAT_META_LINE.match(ln))
        ]
        if not non_empty:
            continue
        if has_heading and head is not None:
            tail = non_empty[-len(mount_idxs):]
            if mount_idxs != tail:
                bad_last = True
    no_heading_with_mount = any_valid_mount and not has_heading
    return bad_last, mount_on_heading, no_heading_with_mount


def extract_input_whitelist_from_mcp_data(mcp_data: str) -> set[str]:
    """从 extra_info.mcp_data (JSON string / dict / list) 中抽取 component_name 白名单."""
    if not mcp_data:
        return set()
    if isinstance(mcp_data, (dict, list)):
        raw = mcp_data
    else:
        try:
            raw = json.loads(mcp_data)
        except Exception:
            # 兜底: 直接正则
            return set(re.findall(r'"component_name"\s*:\s*"([^"]+)"', str(mcp_data)))
    names: set[str] = set()
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                nm = item.get("component_name")
                if nm:
                    names.add(str(nm))
    return names


def classify(
    resp: str,
    *,
    input_components: set[str] | None = None,
) -> tuple[str, list[str], list[tuple[str, str]]]:
    issues: list[str] = []
    resp_bare = _strip_code_fences(resp)
    n_comp_open = resp_bare.count("<component_name>")
    n_comp_close = resp_bare.count("</component_name>")
    n_guide_open = resp_bare.count("<guide>")
    n_guide_close = resp_bare.count("</guide>")
    n_comp = max(n_comp_open, n_comp_close)
    n_guide = max(n_guide_open, n_guide_close)
    pairs = PAT_PAIR.findall(resp_bare)
    line_pairs = PAT_LINE.findall(resp_bare)

    if n_comp == 0 and n_guide == 0:
        base = [CAT_MISS]
        if input_components:
            base.append(CAT_UNMOUNTED_ALLOWED)
        return CAT_MISS, base, pairs

    tag_unclosed = (n_comp_open != n_comp_close) or (n_guide_open != n_guide_close)
    if n_comp > 0 and n_guide == 0:
        issues.append(CAT_NO_GUIDE)
    if n_guide > 0 and n_comp == 0:
        issues.append(CAT_NO_COMP)
    if n_comp > 0 and n_guide > 0:
        if tag_unclosed or len(pairs) != n_comp or len(pairs) != n_guide:
            issues.append(CAT_BAD_PAIR)
        elif len(line_pairs) != len(pairs):
            issues.append(CAT_NOT_LINE)

    empty_flag = any(not g.strip() or not c.strip() for g, c in pairs)
    if not empty_flag:
        empty_flag = any(not g.strip() for g in PAT_GUIDE.findall(resp_bare))
    if not empty_flag:
        empty_flag = any(not c.strip() for c in PAT_COMP_NAME.findall(resp_bare))
    if empty_flag:
        issues.append(CAT_EMPTY)

    names = [c.strip() for c in PAT_COMP_NAME.findall(resp_bare) if c.strip()]
    if len(names) != len(set(names)):
        issues.append(CAT_DUP)
    if any(not PAT_VALID_COMP_NAME.match(nm) for nm in names):
        issues.append(CAT_NON_ASCII_NAME)

    bad_last, on_heading, no_head = check_placement(resp_bare)
    if line_pairs:
        if bad_last:
            issues.append(CAT_NOT_LAST)
        if no_head:
            issues.append(CAT_NO_HEAD)
    if on_heading:
        issues.append(CAT_ON_HEADING)

    if input_components is not None:
        used = set(names)
        if used and input_components and not used.issubset(input_components):
            issues.append(CAT_UNKNOWN_COMP)
        if input_components and not input_components.issubset(used):
            issues.append(CAT_UNMOUNTED_ALLOWED)

    if not issues:
        return CAT_OK, [CAT_OK], pairs
    severity = {c: i for i, c in enumerate(ALL_CATS)}
    primary = max(issues, key=lambda c: severity.get(c, -1))
    return primary, issues, pairs


# ==========================================================================
# Scorer
# ==========================================================================
@register_scorer("MCPComponentFormatScorer")
class MCPComponentFormatScorer(RewardScorer):
    """MCP 智能组件挂载格式合规打分器."""

    def score(
        self,
        response: str,
        input_extra_info: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> ScoreResult:
        resp = self.preprocess_response(response or "")

        # 白名单来源: kwargs.input_whitelist > extra_info.mcp_data
        wl = kwargs.get("input_whitelist")
        if wl:
            whitelist = set(str(x) for x in wl if x)
        else:
            whitelist = extract_input_whitelist_from_mcp_data(
                input_extra_info.get("mcp_data", "")
            )
        wl_arg = whitelist if whitelist else None

        primary, issues, pairs = classify(resp, input_components=wl_arg)

        # 逐条 kwargs 优先于 YAML 中的 scorer params。
        strict_line = bool(
            kwargs.get("strict_line", self.params.get("strict_line", True))
        )
        strict_placement = bool(
            kwargs.get(
                "strict_placement", self.params.get("strict_placement", True)
            )
        )
        strict_unique = bool(
            kwargs.get("strict_unique", self.params.get("strict_unique", True))
        )
        require_mount = bool(
            kwargs.get("require_mount", self.params.get("require_mount", True))
        )

        nonblocking_issues = set()
        if not strict_line:
            nonblocking_issues.add(CAT_NOT_LINE)
        if not strict_placement:
            nonblocking_issues.add(CAT_NOT_LAST)
        if not strict_unique:
            nonblocking_issues.add(CAT_DUP)
        if not require_mount:
            nonblocking_issues.update({CAT_MISS, CAT_UNMOUNTED_ALLOWED})

        blocking_issues = [
            issue
            for issue in issues
            if issue != CAT_OK and issue not in nonblocking_issues
        ]
        passed = not blocking_issues

        score = 1.0 if passed else 0.0
        return ScoreResult(
            scores={"score": score},
            extra_info={
                "primary_cat": primary,
                "all_issues": issues,
                "blocking_issues": blocking_issues,
                "pair_count": len(pairs),
                "whitelist": sorted(whitelist),
                "strict_line": strict_line,
                "strict_placement": strict_placement,
                "strict_unique": strict_unique,
                "require_mount": require_mount,
            },
        )
