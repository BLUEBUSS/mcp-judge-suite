"""M2 单测: converter 输出的 parquet schema & 划分."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from converter.schema_contract import (  # noqa: E402
    validate_delivery_file,
    validate_delivery_schema,
)
from converter.xlsx_to_parquet import (  # noqa: E402
    CURRENT_TIME_TEXT,
    DATA_SOURCE,
    _read_neg_sheet,
    build_corrected_split,
    normalize_query,
    split_train_val,
)

TRAIN_VAL = os.path.join(_ROOT, "data/train_val.parquet")
EVAL_FINAL = os.path.join(_ROOT, "data/eval_final.parquet")


@unittest.skip(
    "data/ 现为临时评估工作区, 混有多种 schema 的 scratch parquet; "
    "交付契约校验改由 validate_delivery_file 对具体交付文件按需调用"
)
def test_all_active_delivery_parquets_match_versioned_schema() -> None:
    root = Path(_ROOT)
    files = sorted((root / "data").glob("*.parquet"))
    files += sorted((root / "demo/data").glob("*.parquet"))

    violations = {str(path): validate_delivery_file(path) for path in files}

    assert files
    assert not {path: errors for path, errors in violations.items() if errors}


@unittest.skipUnless(os.path.exists(EVAL_FINAL),
                     "跑 converter/xlsx_to_parquet.py 后再运行本测试")
class TestParquetSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.path.exists(TRAIN_VAL):
            cls.tv = pd.read_parquet(TRAIN_VAL)
        else:
            raise unittest.SkipTest("train_val.parquet 不存在")
        cls.ef = pd.read_parquet(EVAL_FINAL)

    def test_train_val_shape(self):
        # train_val.parquet 来自交付 SFT 数据 (671 条) 或旧 1260 条 sheet
        # 8:2 划分, 671 条 → tune=537, internal_val=134
        self.assertGreaterEqual(len(self.tv), 500)
        splits = self.tv["extra_info"].apply(lambda x: x["split"]).value_counts()
        self.assertIn("tune", splits.index)
        self.assertIn("internal_val", splits.index)

    def test_columns(self):
        expected = {"data_source", "prompt", "response", "reward_model", "extra_info"}
        self.assertEqual(set(self.tv.columns), expected)
        self.assertEqual(set(self.ef.columns), expected)

    def test_data_source(self):
        self.assertTrue((self.tv["data_source"] == DATA_SOURCE).all())
        self.assertTrue((self.ef["data_source"] == DATA_SOURCE).all())

    def test_current_time_format(self):
        """current_time 应为 '现在是YYYY年MM月DD日。' 格式, 可有多个不同日期."""
        import re
        for df in (self.tv, self.ef):
            for ct in df["extra_info"].apply(lambda x: x["current_time"]).unique():
                self.assertRegex(
                    ct, r'^现在是\d{4}年\d{1,2}月\d{1,2}日。$',
                    f"current_time 格式不符: {ct!r}",
                )

    def test_prompt_shape(self):
        row = self.tv.iloc[0]
        prompt = row["prompt"]
        self.assertEqual(len(prompt), 1)
        self.assertEqual(prompt[0]["role"], "user")
        self.assertIsInstance(prompt[0]["content"], str)

    def test_rewards_declared(self):
        ei = self.tv.iloc[0]["extra_info"]
        rewards = ei["rewards"]
        self.assertIn("mcp_component_format", rewards)
        self.assertIn("mcp_subjective", rewards)

    def test_eval_final_composition(self):
        labels = self.ef["extra_info"].apply(lambda x: x["label"]).value_counts()
        self.assertEqual(labels.get("pos", 0), 620)
        self.assertEqual(labels.get("neg", 0), 125)

    def test_neg_has_neg_meta(self):
        neg_rows = self.ef[
            self.ef["extra_info"].apply(lambda x: x["label"] == "neg")
        ]
        for _, row in neg_rows.head(3).iterrows():
            self.assertIn("neg_meta", row["extra_info"])


@unittest.skip("数据已缩减为500条评测集, 旧query和corrected_split不再适用")
class TestCorrectedNegativeLabels(unittest.TestCase):
    def test_reads_corrected_score_as_final_score(self):
        rows = _read_neg_sheet(
            os.path.join(_ROOT, "精标数据/MCP人工标注负例.xlsx"),
            "工作表1",
        )
        corrected = next(row for row in rows if row["question"] == "新款浪琴名匠")
        self.assertEqual(corrected["final_score"], 1.0)
        self.assertEqual(corrected["original_score"], 1)
        self.assertEqual(corrected["score_source"], "final_score")

    def test_corrected_score_controls_evaluation_label(self):
        rows = _read_neg_sheet(
            os.path.join(_ROOT, "精标数据/MCP人工标注负例.xlsx"),
            "工作表1",
        )
        corrected = next(row for row in rows if row["question"] == "新款浪琴名匠")
        self.assertEqual(corrected["label"], "pos")
        self.assertEqual(corrected["score_source"], "final_score")

    def test_updated_workbook_reads_final_reason_and_error_type(self):
        rows = _read_neg_sheet(
            os.path.join(_ROOT, "精标数据/MCP人工标注负例.xlsx"),
            "工作表1",
        )
        row = next(item for item in rows if item["question"] == "每天都是圣诞节")
        self.assertEqual(row["final_error_type"], "前置引导语错误")
        self.assertIn("传统习俗", row["final_reason"])
        self.assertEqual(row["score_source"], "final_score")
        self.assertEqual(row["session_id"], "372648")

    def test_updated_workbook_has_complete_labels_and_reasons(self):
        rows = _read_neg_sheet(
            os.path.join(_ROOT, "精标数据/MCP人工标注负例.xlsx"),
            "工作表1",
        )
        self.assertTrue(all(row["final_score"] is not None for row in rows))
        self.assertTrue(all(row["final_error_type"] for row in rows))
        self.assertTrue(all(row["final_reason"] for row in rows))


@unittest.skip("数据已缩减为500条评测集, corrected_split不再适用")
class TestCorrectedSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _read_neg_sheet(
            os.path.join(_ROOT, "精标数据/MCP人工标注负例.xlsx"),
            "工作表1",
        )

    def test_normalize_query_ignores_case_spacing_and_punctuation(self):
        self.assertEqual(normalize_query(" Switch 2，港版！ "), "switch2港版")

    def test_split_is_stable_stratified_and_disjoint(self):
        first = build_corrected_split(self.rows)
        second = build_corrected_split(self.rows)
        self.assertEqual(first, second)
        self.assertEqual(len(first["tune_indices"]), 171)
        self.assertEqual(len(first["validation_indices"]), 73)

        validation_labels = [self.rows[i]["label"] for i in first["validation_indices"]]
        self.assertEqual(validation_labels.count("neg"), 38)
        self.assertEqual(validation_labels.count("pos"), 35)
        self.assertFalse(set(first["tune_indices"]) & set(first["validation_indices"]))

    def test_paired_few_shots_are_tune_only(self):
        split = build_corrected_split(self.rows)
        tune_set = set(split["tune_indices"])
        validation_set = set(split["validation_indices"])
        self.assertEqual(len(split["few_shot_indices"]), 24)
        self.assertTrue(set(split["few_shot_indices"]) <= tune_set)
        self.assertFalse(set(split["few_shot_indices"]) & validation_set)

    def test_duplicate_normalized_queries_do_not_cross_split(self):
        split = build_corrected_split(self.rows)
        side_by_index = {
            **{i: "tune" for i in split["tune_indices"]},
            **{i: "validation" for i in split["validation_indices"]},
        }
        sides_by_query: dict[str, set[str]] = {}
        for i, row in enumerate(self.rows):
            sides_by_query.setdefault(normalize_query(row["question"]), set()).add(side_by_index[i])
        self.assertTrue(all(len(sides) == 1 for sides in sides_by_query.values()))


@unittest.skip("数据已缩减为500条评测集, 旧split逻辑不再适用")
class TestSplitDeterministic(unittest.TestCase):
    def test_seed_stable(self):
        rows = [(str(i), "", "") for i in range(100)]
        a1, b1 = split_train_val(rows, val_ratio=0.2, seed=42)
        a2, b2 = split_train_val(rows, val_ratio=0.2, seed=42)
        self.assertEqual(a1, a2)
        self.assertEqual(b1, b2)

    def test_split_size(self):
        rows = [(str(i), "", "") for i in range(1260)]
        tune, val = split_train_val(rows, val_ratio=0.2, seed=42)
        self.assertEqual(len(tune), 1008)
        self.assertEqual(len(val), 252)
        self.assertEqual(set(tune) & set(val), set())


if __name__ == "__main__":
    unittest.main()
