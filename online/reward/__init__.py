"""MCP Judge · reward 基类包.

对外导出:
    RewardScorer      —— 打分器基类
    ScoreResult       —— 单条打分结果 pydantic 模型
    register_scorer   —— 注册装饰器
    ScorerRegistry    —— 注册表 (name -> class)
    load_scorer_from_yaml —— 由 yaml 配置动态构造 scorer 实例
    aggregate_scores  —— main/format 连乘 + style 加权聚合
"""
from .reward import RewardScorer, ScoreResult
from .generator import (
    register_scorer,
    ScorerRegistry,
    load_scorer_from_yaml,
    aggregate_scores,
    ScorerConfig,
)

__all__ = [
    "RewardScorer",
    "ScoreResult",
    "register_scorer",
    "ScorerRegistry",
    "load_scorer_from_yaml",
    "aggregate_scores",
    "ScorerConfig",
]
