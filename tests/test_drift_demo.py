"""Tests for the induced-drift demo (scripts/drift_demo.py)."""

import json

import pytest

from scripts import drift_demo


def test_new_log_lines_returns_only_lines_written_after_start(tmp_path):
    log = tmp_path / "predictions.jsonl"
    log.write_text("old-1\nold-2\n", encoding="utf-8")
    start = drift_demo.count_lines(log)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("new-1\nnew-2\n\n")
    assert drift_demo.new_log_lines(log, start, expected=2, wait=0.1) == ["new-1", "new-2"]


def test_count_lines_of_missing_log_is_zero(tmp_path):
    assert drift_demo.count_lines(tmp_path / "absent.jsonl") == 0


def test_limit_below_fifty_is_rejected():
    with pytest.raises(SystemExit):
        drift_demo.main(["--offline", "--limit", "10"])


@pytest.mark.real_artifacts
def test_offline_demo_detects_induced_drift_but_not_baseline(tmp_path):
    for source in drift_demo.SCENARIOS.values():
        if not source.exists():
            pytest.skip(f"{source} not available — run `dvc pull`")
    assert drift_demo.main(["--offline", "--limit", "400", "--out", str(tmp_path)]) == 0
    baseline, induced = json.loads((tmp_path / "demo_summary.json").read_text(encoding="utf-8"))
    assert baseline["scenario"] == "baseline" and induced["scenario"] == "induced_drift"
    # Same-population traffic stays below the dataset-drift rule; induced drift is caught.
    assert not baseline["dataset_drift"] and not baseline["retrain_needed"]
    assert induced["dataset_drift"] and induced["prediction_drift"] and induced["retrain_needed"]
    assert induced["drifted_features"] > baseline["drifted_features"]
