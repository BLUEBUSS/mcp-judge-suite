from __future__ import annotations

import json

import pandas as pd

from converter.export_online_review import build_review_payload


def _sample(query: str, response: str, candidate: bool):
    candidates = (
        [{"id": "MCP_1", "title": "商品", "source": "mcp", "content": "卡片"}]
        if candidate
        else []
    )
    return {
        "response": response,
        "extra_info": {
            "user_query": query,
            "source_index": 1,
            "candidate_ids": ["MCP_1"] if candidate else [],
            "mcp_candidates": candidates,
        },
    }


def test_build_review_payload_merges_source_and_judge_details() -> None:
    frame = pd.DataFrame(
        [
            _sample("正常问题", "正常回答", False),
            _sample("问题样本", "以下商品：\n[MCP_1]", True),
        ]
    )
    details = [
        {
            "idx": 0,
            "total": 1.0,
            "details": {
                "online_mcp_format": {"score": 1.0},
                "online_mcp_subjective": {"score": 1.0},
            },
            "extras": {
                "online_mcp_format": {"primary_cat": "合规"},
                "online_mcp_subjective": {
                    "skipped": True,
                    "reason": "不适用",
                },
            },
        },
        {
            "idx": 1,
            "total": 0.0,
            "details": {
                "online_mcp_format": {"score": 1.0},
                "online_mcp_subjective": {"score": 0.0},
            },
            "extras": {
                "online_mcp_format": {
                    "primary_cat": "合规",
                    "blocking_issues": [],
                },
                "online_mcp_subjective": {
                    "reason": "relevance=30",
                    "guide": "以下商品：",
                    "fluency_score": 90,
                    "relevance_score": 30,
                    "repeat_count": 0,
                    "relevance_reason": "卡片跨品类",
                    "component_item_checks_reason": "第1件不匹配",
                },
            },
        },
    ]

    payload = build_review_payload(frame, details)

    assert payload["summary"] == {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "evaluation_errors": 0,
        "format_failed": 0,
        "subjective_failed": 1,
    }
    assert len(payload["all_rows"]) == 2
    assert len(payload["issue_rows"]) == 1
    issue = payload["issue_rows"][0]
    assert issue["source_row"] == 2
    assert issue["query"] == "问题样本"
    assert issue["machine_result"] == "不通过"
    assert issue["failure_stage"] == "主观质量"
    assert issue["guide"] == "以下商品："
    assert json.loads(issue["mcp_candidates"])[0]["id"] == "MCP_1"
