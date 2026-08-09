from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PRIVATE_GOLD_DIR = ROOT / "精标数据"


@pytest.mark.skipif(not PRIVATE_GOLD_DIR.exists(), reason="private gold data is not distributed")
def test_four_gsb_batches_are_split_by_novel_response_in_time_order():
    from converter.build_new_human_gold_split import build_frozen_split

    split = build_frozen_split(PRIVATE_GOLD_DIR)

    assert len(split["dev_train"]) == 200
    assert len(split["dev_validation"]) == 100
    assert len(split["blackbox_0722"]) == 100
    assert len(split["blackbox_0722_late"]) == 75
    assert len(split["blackbox_combined"]) == 175
    assert len(split["stability_controls"]) == 275

    assert Counter(row["human_label"] for row in split["dev_train"]) == {
        "pos": 138,
        "neg": 62,
    }
    assert Counter(row["human_label"] for row in split["dev_validation"]) == {
        "pos": 70,
        "neg": 30,
    }
    assert Counter(row["human_label"] for row in split["blackbox_combined"]) == {
        "pos": 140,
        "neg": 35,
    }

    assert {row["model"] for row in split["dev_validation"]} == {"lite"}
    assert {row["model"] for row in split["blackbox_combined"]} == {"lite"}
    assert {row["model"] for row in split["stability_controls"]} == {"qwen"}

    train_fp = {row["fingerprint"] for row in split["dev_train"]}
    validation_fp = {row["fingerprint"] for row in split["dev_validation"]}
    blackbox_fp = {row["fingerprint"] for row in split["blackbox_combined"]}
    assert train_fp.isdisjoint(validation_fp)
    assert train_fp.isdisjoint(blackbox_fp)
    assert validation_fp.isdisjoint(blackbox_fp)
    assert len(train_fp | validation_fp | blackbox_fp) == 475


def test_frozen_split_rejects_conflicting_labels_for_identical_response():
    from converter.build_new_human_gold_split import validate_duplicate_labels

    rows = [
        {"fingerprint": "same", "human_label": "pos", "source_file": "a", "excel_row": 2},
        {"fingerprint": "same", "human_label": "neg", "source_file": "b", "excel_row": 3},
    ]

    try:
        validate_duplicate_labels(rows)
    except ValueError as exc:
        assert "人工标签冲突" in str(exc)
    else:
        raise AssertionError("expected conflicting labels to be rejected")
