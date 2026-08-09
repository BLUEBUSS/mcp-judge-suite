"""Scorer 注册表 + yaml 加载 + 分数聚合.

聚合规则 (对齐 GRPO CustomScorer.md):
- main / format 类型: 连乘 (任一为 0 则总分为 0), 忽略 weight
- style 类型: score * weight 后加到 style_sum
- 最终 total = product(main+format) + style_sum (可根据业务再调)
"""
from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

from .reward import RewardScorer, ScoreResult

logger = logging.getLogger(__name__)


# ==========================================================================
# 注册表
# ==========================================================================
ScorerRegistry: dict[str, type[RewardScorer]] = {}


def register_scorer(name: str):
    """装饰器: 把 scorer 子类注册到 ScorerRegistry."""
    def _wrap(cls: type[RewardScorer]) -> type[RewardScorer]:
        if not issubclass(cls, RewardScorer):
            raise TypeError(f"{cls} 不是 RewardScorer 子类")
        if name in ScorerRegistry and ScorerRegistry[name] is not cls:
            logger.warning("scorer name=%s 已存在, 覆盖为 %s", name, cls)
        ScorerRegistry[name] = cls
        return cls
    return _wrap


# ==========================================================================
# yaml 配置模型
# ==========================================================================
@dataclass
class ScorerConfig:
    """打分器 yaml 解析结果."""
    model_name: str
    scorer: str
    name: str
    type: str  # main / format / style
    enabled: bool = True
    data_source_filter: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def is_applicable(self, data_source: str) -> bool:
        """判断本 scorer 对给定 data_source 是否生效."""
        if not self.data_source_filter:
            return True
        return data_source in self.data_source_filter


def load_yaml(config_path: str) -> ScorerConfig:
    """读取 yaml 并返回 ScorerConfig."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    required = ("model_name", "scorer", "name", "type")
    for k in required:
        if k not in raw:
            raise ValueError(f"{config_path} 缺少必填字段: {k}")
    if raw["type"] not in ("main", "format", "style"):
        raise ValueError(f"{config_path} type 必须是 main/format/style")
    return ScorerConfig(
        model_name=str(raw["model_name"]),
        scorer=str(raw["scorer"]),
        name=str(raw["name"]),
        type=str(raw["type"]),
        enabled=bool(raw.get("enabled", True)),
        data_source_filter=list(raw.get("data_source_filter") or []),
        params=dict(raw.get("params") or {}),
    )


def load_scorer_from_yaml(
    config_path: str,
    *,
    module_search_prefix: str = "reward.scores",
    prompts_root: Optional[str] = None,
    defaults: Optional[dict[str, Any]] = None,
) -> tuple[ScorerConfig, RewardScorer]:
    """由 yaml 动态构造 scorer 实例.

    - module_search_prefix: 单文件版本时以 {prefix}.{model_name} 作 import 路径
    - prompts_root: 若提供, 会把 params 里以 "prompt_template" 开头的相对路径拼成绝对路径
    - defaults: 用于回填 params 中缺失的公共字段 (url/key/model 等)
    """
    cfg = load_yaml(config_path)

    # 动态 import: 优先按 {module_search_prefix}.{model_name} 加载
    module_name = f"{module_search_prefix}.{cfg.model_name}"
    try:
        importlib.import_module(module_name)
    except ImportError as e:
        logger.warning("import %s 失败: %s, 请确保子类已被显式 import", module_name, e)

    if cfg.scorer not in ScorerRegistry:
        raise LookupError(
            f"scorer '{cfg.scorer}' 未注册, 已注册: {sorted(ScorerRegistry)}"
        )

    params = dict(cfg.params)
    params.update(defaults or {})

    if prompts_root:
        for k, v in list(params.items()):
            if isinstance(k, str) and k.startswith("prompt_template") and isinstance(v, str):
                if not os.path.isabs(v):
                    params[k] = os.path.join(prompts_root, v)

    scorer_cls = ScorerRegistry[cfg.scorer]
    instance = scorer_cls(params=params)
    return cfg, instance


# ==========================================================================
# 聚合
# ==========================================================================
def aggregate_scores(
    per_scorer: list[tuple[ScorerConfig, ScoreResult]],
) -> dict[str, Any]:
    """把多个 scorer 的 ScoreResult 聚合为一条样本的总分.

    聚合规则 (对齐 GRPO CustomScorer.md):
    - main / format 类型: 连乘 (任一为 0 则总分为 0), weight 忽略.
    - style 类型: score * weight 加到 style_sum.
      · data_source 不匹配时贡献 0 (文档 line 39 明确), 非跳过.
    - 最终 total = product(main+format) + style_sum.
    """
    main_product = 1.0
    style_sum = 0.0
    details: dict[str, Any] = {}
    any_main_or_format = False

    for cfg, result in per_scorer:
        score_val = float(result.scores.get("score", 0.0))
        weight = float(cfg.params.get("weight", 1.0))
        entry: dict[str, Any] = {
            "score": score_val,
            "type": cfg.type,
            "weight": weight,
        }
        if cfg.type in ("main", "format"):
            any_main_or_format = True
            if not cfg.enabled:
                entry["skipped"] = True
            else:
                main_product *= score_val
        elif cfg.type == "style":
            # data_source_filter 不匹配时 score_val 依赖上层路由 (应传 0.0 进来)
            # 但为安全起见, 这里 weight>0 + score_val 已经正确反映贡献
            style_sum += score_val * weight
        details[cfg.name] = entry

    if not any_main_or_format:
        main_product = 0.0

    total = main_product + style_sum
    return {
        "total": total,
        "main_product": main_product if any_main_or_format else 0.0,
        "style_sum": style_sum,
        "details": details,
    }
