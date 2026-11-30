"""Tests for the induced-drift demo (scripts/drift_demo.py)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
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


def test_limit_below_fifty_does_not_prepare_shifted_batch(monkeypatch):
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("ensure_shifted_batch should not run before CLI validation")

    monkeypatch.setattr(drift_demo, "ensure_shifted_batch", fail_if_called)
    with pytest.raises(SystemExit):
        drift_demo.main(["--offline", "--limit", "10"])
    assert not called


def test_shifted_batch_generation(tmp_path):
    source_path = drift_demo.SCENARIOS["baseline"]
    if not source_path.exists():
        pytest.skip(f"{source_path} not available")
    target_path = tmp_path / "nested" / "batches" / "batch_shifted.csv"

    # Directory should be created automatically if missing
    assert not target_path.parent.exists()
    result_path = drift_demo.ensure_shifted_batch(target_path, source_path)
    assert result_path == target_path
    assert target_path.exists()

    original = pd.read_csv(source_path)
    shifted = pd.read_csv(target_path)

    # Preserve column names and order
    assert list(shifted.columns) == list(original.columns)

    # Preserve column data types
    for col in original.columns:
        assert shifted[col].dtype == original[col].dtype

    # Preserve target labels
    pd.testing.assert_series_equal(shifted["cardiometabolic"], original["cardiometabolic"])

    # Verify features increased on average
    assert shifted["age"].mean() > original["age"].mean()
    assert shifted["bmi"].dropna().mean() > original["bmi"].dropna().mean()
    assert shifted["sbp"].dropna().mean() > original["sbp"].dropna().mean()


def test_shifted_batch_reproducibility():
    source_path = drift_demo.SCENARIOS["baseline"]
    if not source_path.exists():
        pytest.skip(f"{source_path} not available")

    df1 = drift_demo.generate_shifted_batch(source_path, seed=42)
    df2 = drift_demo.generate_shifted_batch(source_path, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_shifted_batch_valid_ranges_and_clipping():
    source_path = drift_demo.SCENARIOS["baseline"]
    if not source_path.exists():
        pytest.skip(f"{source_path} not available")

    shifted = drift_demo.generate_shifted_batch(source_path)

    age_min, age_max = drift_demo.get_feature_bounds("age")
    bmi_min, bmi_max = drift_demo.get_feature_bounds("bmi")
    sbp_min, sbp_max = drift_demo.get_feature_bounds("sbp")

    assert shifted["age"].between(age_min, age_max).all()
    assert shifted["bmi"].dropna().between(bmi_min, bmi_max).all()
    assert shifted["sbp"].dropna().between(sbp_min, sbp_max).all()

    # Test extreme edge cases and clipping
    extreme_df = pd.DataFrame({
        "seqn": [1, 2],
        "age": [75, 80],
        "bmi": [78.0, np.nan],
        "sbp": [255.0, np.nan],
        "cardiometabolic": [0, 1],
    })
    clipped = drift_demo.generate_shifted_batch(extreme_df, age_delta=20, bmi_delta=10.0, sbp_delta=20.0)

    # age 75+20=95 -> clipped to 80; age 80+20=100 -> clipped to 80
    assert (clipped["age"] == age_max).all()
    assert clipped["age"].dtype == extreme_df["age"].dtype

    # bmi 78+10=88 -> clipped to 80.0; NaN preserved
    assert clipped["bmi"].iloc[0] == bmi_max
    assert pd.isna(clipped["bmi"].iloc[1])

    # sbp 255+20=275 -> clipped to 260.0; NaN preserved
    assert clipped["sbp"].iloc[0] == sbp_max
    assert pd.isna(clipped["sbp"].iloc[1])

    # cardiometabolic preserved
    pd.testing.assert_series_equal(clipped["cardiometabolic"], extreme_df["cardiometabolic"])


def test_shifted_batch_existing_file_preserved(tmp_path):
    source_path = drift_demo.SCENARIOS["baseline"]
    target_path = tmp_path / "batch_shifted.csv"
    sentinel_content = "custom,sentinel,content\n1,2,3\n"
    target_path.write_text(sentinel_content, encoding="utf-8")

    result_path = drift_demo.ensure_shifted_batch(target_path, source_path)
    assert result_path == target_path
    assert target_path.read_text(encoding="utf-8") == sentinel_content


@pytest.mark.real_artifacts
def test_offline_demo_detects_induced_drift_but_not_baseline(tmp_path):
    if not drift_demo.SCENARIOS["baseline"].exists():
        pytest.skip(f"{drift_demo.SCENARIOS['baseline']} not available — run `dvc pull`")
    assert drift_demo.main(["--offline", "--limit", "400", "--out", str(tmp_path)]) == 0
    baseline, induced = json.loads((tmp_path / "demo_summary.json").read_text(encoding="utf-8"))
    assert baseline["scenario"] == "baseline" and induced["scenario"] == "induced_drift"
    # Same-population traffic stays below the dataset-drift rule; induced drift is caught.
    assert not baseline["dataset_drift"] and not baseline["retrain_needed"]
    assert induced["dataset_drift"] and induced["prediction_drift"] and induced["retrain_needed"]
    assert induced["drifted_features"] > baseline["drifted_features"]
