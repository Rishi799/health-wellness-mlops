"""Tests for the MLOps pipeline dashboard (scripts/build_pipeline_dashboard.py).

All tests are offline: they read the evidence files committed in the repository
(or none at all) and never call the live API or MLflow.
"""

import json
import re

from scripts import build_pipeline_dashboard as dash

STAGE_IDS = ["data", "validation", "training", "registry", "quality", "cicd", "deployment",
             "monitoring", "degradation", "trigger", "challenger", "governance"]


def test_builds_from_repository_evidence(tmp_path):
    assert dash.main(["--out", str(tmp_path)]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    for stage_id in STAGE_IDS:
        assert f'id="{stage_id}"' in page
    # Key numbers come straight from the committed reports.
    assert "5,536 adults" in page
    assert "358 checks · 0 failed" in page
    assert "0.850" in page and "0.827" in page
    assert "Induced drift" in page and "Negative control" in page
    text = re.sub(r"data:image/[a-z]+;base64,[A-Za-z0-9+/=]+", "", page)  # ignore embedded images
    assert not re.search(r"\bnan\b", text, re.IGNORECASE)  # no missing numbers rendered


def test_every_stage_has_a_known_status_and_evidence():
    stages = dash.stages(dash.collect(dash.ROOT))
    assert [s["id"] for s in stages] == STAGE_IDS
    for stage in stages:
        assert stage["status"] in {dash.PASS, dash.WARN, dash.FAIL, dash.INFO, dash.MISSING}
        assert stage["evidence"], stage["id"]


def test_offline_build_does_not_claim_live_status():
    stages = {s["id"]: s for s in dash.stages(dash.collect(dash.ROOT))}
    assert stages["deployment"]["status"] == dash.INFO
    assert "not checked" in stages["deployment"]["headline"]


def test_missing_evidence_is_reported_not_fatal(tmp_path):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    data = dash.collect(empty_root)
    stages = {s["id"]: s for s in dash.stages(data)}
    assert stages["validation"]["status"] == dash.MISSING
    assert stages["quality"]["status"] == dash.MISSING
    assert stages["governance"]["status"] == dash.MISSING
    html = dash.render(data)
    assert "not available" in html


def test_failed_validation_shows_as_failure(tmp_path):
    report = {"passed": False, "reports": [{"schema": "merged", "rows": 10, "n_checks": 5, "n_failed": 2}]}
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/validation_2017-2018.json").write_text(json.dumps(report), encoding="utf-8")
    stages = {s["id"]: s for s in dash.stages(dash.collect(tmp_path))}
    assert stages["validation"]["status"] == dash.FAIL
    assert stages["validation"]["headline"] == "5 checks · 2 failed"


def test_live_health_is_used_when_requested(monkeypatch):
    responses = {"/health": {"status": "healthy", "model_version": "2"},
                 "/model-info": {"service_git_commit": "abcdef1234"}}
    monkeypatch.setattr(dash, "fetch_json", lambda url, timeout=60: next(
        (v for k, v in responses.items() if url.endswith(k)), None))
    stages = {s["id"]: s for s in dash.stages(dash.collect(dash.ROOT, live=True))}
    assert stages["deployment"]["status"] == dash.PASS
    assert "commit abcdef1" in stages["deployment"]["headline"]


def test_unreachable_live_api_shows_failure(monkeypatch):
    monkeypatch.setattr(dash, "fetch_json", lambda url, timeout=60: None)
    stages = {s["id"]: s for s in dash.stages(dash.collect(dash.ROOT, live=True))}
    assert stages["deployment"]["status"] == dash.FAIL


def test_playground_page_and_tool_links_are_rendered():
    page = dash.render(dash.collect(dash.ROOT))
    assert 'id="page-playground"' in page and 'href="#playground"' in page
    for key in ("low", "high", "young"):
        assert f'data-preset="{key}"' in page
    for key in ("dagshub", "mlflow", "api_docs", "grafana", "repo", "dagshub_data", "mlflow_models"):
        assert f'href="{dash.LINKS[key]}"' in page


def test_offline_simulator_matches_the_served_model():
    import pytest
    sim = dash.export_simulator(dash.ROOT)
    if sim is None:
        pytest.skip("models/model.skops not available (dvc pull not run)")
    from src.api.predictor import Predictor
    from src.api.schemas import PredictionInput
    predictor = Predictor()
    predictor.load()
    assert sim["version"] == predictor.model_version
    for preset in dash.PLAYGROUND_PRESETS.values():
        live = predictor.predict(PredictionInput(**preset["values"])).probability
        z = sim["intercept"]
        coef = iter(sim["coef"])
        for f in sim["numeric"]:
            v = preset["values"].get(f["name"], f["median"])
            z += next(coef) * ((v - f["mean"]) / f["scale"])
        for f in sim["categorical"]:
            v = preset["values"].get(f["name"], f["fill"])
            for c in f["categories"]:
                z += next(coef) * (1.0 if str(c) == str(v) or c == v else 0.0)
        assert abs(1 / (1 + __import__("math").exp(-z)) - live) < 1e-4
