"""AIF360 group-fairness metrics: hand-checked values, input validation and agreement with Fairlearn."""

import json
from pathlib import Path

import pytest

from src.monitoring.aif360_metrics import group_metrics

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/fairness/aif360_summary.json"


def test_metrics_match_hand_calculation():
    # Compared group (0): 4 people, 2 at risk, 1 caught, 1 flagged in total -> selection 0.25, TPR 0.5, FPR 0.
    # Reference group (1): 4 people, 2 at risk, 2 caught, 1 false alarm   -> selection 0.75, TPR 1.0, FPR 0.5.
    labels = [1, 1, 0, 0, 1, 1, 0, 0]
    preds = [1, 0, 0, 0, 1, 1, 1, 0]
    group = [0, 0, 0, 0, 1, 1, 1, 1]
    result = group_metrics(labels, preds, group, "B", "A")
    m = result["metrics"]
    assert m["disparate_impact"] == pytest.approx(0.25 / 0.75)
    assert m["statistical_parity_difference"] == pytest.approx(-0.5)
    assert m["equal_opportunity_difference"] == pytest.approx(-0.5)
    assert m["average_odds_difference"] == pytest.approx(((0.0 - 0.5) + (0.5 - 1.0)) / 2)
    assert m["false_negative_rate_difference"] == pytest.approx(0.5)
    assert result["compared"]["positives"] == 2 and result["reference"]["true_positive_rate"] == 1.0
    assert set(result["outside_reference_range"]) == set(m)  # every measure is far from parity here


def test_equal_treatment_is_parity():
    result = group_metrics([1, 0, 1, 0], [1, 0, 1, 0], [0, 0, 1, 1], "B", "A")
    assert result["metrics"]["disparate_impact"] == pytest.approx(1.0)
    assert result["metrics"]["equal_opportunity_difference"] == pytest.approx(0.0)
    assert result["outside_reference_range"] == []


def test_group_without_positives_leaves_recall_measures_unavailable():
    result = group_metrics([0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1], "B", "A")
    assert result["compared"]["true_positive_rate"] is None
    assert result["metrics"]["equal_opportunity_difference"] is None


@pytest.mark.parametrize("labels, preds, group", [
    ([1, 0], [1], [0, 1]),          # misaligned
    ([1, 2], [1, 0], [0, 1]),       # non-binary label
    ([1, 0], [1, 0], [1, 1]),       # only one group present
])
def test_invalid_input_is_rejected(labels, preds, group):
    with pytest.raises(ValueError):
        group_metrics(labels, preds, group, "B", "A")


def test_saved_report_agrees_with_fairlearn_recall():
    """AIF360 true-positive rates must equal the recall in the saved Fairlearn reports."""
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert {(r["model"], r["holdout"]) for r in report["results"]} == {
        (m, h) for m in ("champion", "challenger") for h in ("2017", "2021")}
    for result in report["results"]:
        fairlearn = json.loads((ROOT / f"reports/fairness/{result['model']}_{result['holdout']}.json").read_text())
        assert result["data_sha256"] == fairlearn["data_sha256"]
        assert result["source_run_id"] == fairlearn["source_run_id"]
        by_sex = {g["group"]: g for g in fairlearn["sex"]["groups"]}
        sex = result["attributes"]["sex"]
        assert sex["compared"]["true_positive_rate"] == pytest.approx(by_sex["2"]["recall"])
        assert sex["reference"]["true_positive_rate"] == pytest.approx(by_sex["1"]["recall"])
        young = next(g for g in fairlearn["age"]["groups"] if g["group"] == "20-39")
        age = result["attributes"]["age"]
        assert age["compared"]["positives"] == young["positives"]
        assert age["compared"]["true_positive_rate"] == pytest.approx(young["recall"])
