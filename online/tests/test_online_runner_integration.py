from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from converter.online_log_to_parquet import build_samples
from runner.cli import _load_scorers, _score_one

ROOT = Path(__file__).parents[1]
CONFIGS = [
    str(ROOT / "configs" / "score_online_mcp_format.yaml"),
    str(ROOT / "configs" / "score_online_mcp_subjective.yaml"),
]


def _write_one(tmp_path: Path, *, with_candidate: bool, mounted: bool) -> Path:
    mcp_section = """
### MCP信息
[MCP_1] 标题：测试商品
参考特征：来源于mcp-server-youxuan
摘要：商品标题: 测试商品
品牌: 测试
价格: 10元
""" if with_candidate else ""
    response = (
        "普通回答。\n以下是商品参考：\n[MCP_1]"
        if mounted
        else "普通回答。"
    )
    row = {
        "query": "测试问题",
        "prompt": f"### 用户问题\n测试问题\n{mcp_section}",
        "response": response,
    }
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return path


def test_online_configs_load_only_online_scorers() -> None:
    scorers = _load_scorers(CONFIGS, defaults=None)

    assert [config.name for config, _ in scorers] == [
        "online_mcp_format",
        "online_mcp_subjective",
    ]


def test_no_candidate_no_mount_passes_both_scorers_without_api(
    tmp_path: Path,
) -> None:
    sample = build_samples(
        _write_one(tmp_path, with_candidate=False, mounted=False)
    )[0]
    scorers = _load_scorers(CONFIGS, defaults=None)

    results, _ = _score_one(pd.Series(sample), scorers)

    assert len(results) == 2
    assert all(result.scores["score"] == 1.0 for _, result in results)


def test_candidate_without_mount_is_blocked_before_any_useful_subjective_score(
    tmp_path: Path,
) -> None:
    sample = build_samples(
        _write_one(tmp_path, with_candidate=True, mounted=False)
    )[0]
    scorers = _load_scorers(CONFIGS, defaults=None)

    results, _ = _score_one(pd.Series(sample), scorers)
    by_name = {config.name: result for config, result in results}

    assert by_name["online_mcp_format"].scores["score"] == 0.0
    assert by_name["online_mcp_subjective"].scores["score"] == 0.0
    assert by_name["online_mcp_subjective"].extra_info["skipped"] is True
