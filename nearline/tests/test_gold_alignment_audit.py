from converter.build_gold_alignment_audit import (
    compute_binary_metrics,
    compute_three_run_agreement,
)


def test_compute_binary_metrics_reports_both_class_recalls():
    rows = [
        {"label": "pos", "prediction": "pos"},
        {"label": "pos", "prediction": "neg"},
        {"label": "neg", "prediction": "neg"},
        {"label": "neg", "prediction": "neg"},
    ]

    metrics = compute_binary_metrics(rows)

    assert metrics == {
        "total": 4,
        "correct": 3,
        "tp": 1,
        "fn": 1,
        "tn": 2,
        "fp": 0,
        "accuracy": 0.75,
        "positive_recall": 0.5,
        "negative_recall": 1.0,
    }


def test_three_run_agreement_requires_all_three_predictions_to_match():
    runs = [
        ["pos", "neg", "pos"],
        ["pos", "neg", "neg"],
        ["pos", "neg", "pos"],
    ]

    result = compute_three_run_agreement(runs)

    assert result == {
        "total": 3,
        "all_three_same": 2,
        "agreement": 2 / 3,
        "unstable_indices": [2],
    }
