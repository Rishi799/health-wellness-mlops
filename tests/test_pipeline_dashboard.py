"""Tests for the MLOps pipeline dashboard (scripts/build_pipeline_dashboard.py).

All tests are offline: they read the evidence files committed in the repository
(or none at all) and never call the live API or MLflow.
"""

import json
import re

import pytest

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
    assert "10 of 21 features drifted (47.6%" in page
    assert 'data-filter-table="evidently-features"' in page
    assert "Prediction drift: <strong>Not detected</strong>" in page
    assert 'id="fairlearn"' in page and "95% Wilson intervals" in page
    assert "1.3%–31.5%" in page  # Fairlearn v2 recall interval for ages 20–39 on 2021–23.
    assert 'id="shap"' in page and "positive-class log-odds" in page
    assert "age · v2 (rollback): 0.90" in page and "age · v3 (served): 0.80" in page
    for view in ("evidently", "fairlearn", "shap"):
        assert f'href="#{view}"' in page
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


def _extract_grafana_card(page: str) -> str:
    match = re.search(
        r'<section class="card "[^>]*><div class="card-head"><h3>Live service metrics \(Grafana\)</h3>.*?</section>',
        page,
        re.DOTALL,
    )
    assert match is not None, "Grafana card was not rendered"
    return match.group(0)


def test_grafana_public_url_renders_card_and_sidebar_link(monkeypatch, tmp_path):
    public_url = "https://example.grafana.net/public-dashboards/abc123"
    monkeypatch.setenv("GRAFANA_PUBLIC_URL", public_url)
    assert dash.main(["--out", str(tmp_path)]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")

    card_html = _extract_grafana_card(page)
    assert f'href="{public_url}"' in card_html
    assert "data:image/jpeg;base64," in card_html

    sidebar_match = re.search(
        r'<a class="stack-link"[^>]*href="([^"]+)"[^>]*>(?:(?!</a>).)*?<strong>Grafana</strong><small>([^<]+)</small>',
        page,
        re.DOTALL,
    )
    assert sidebar_match is not None
    assert sidebar_match.group(1) == public_url
    assert sidebar_match.group(2) == "Grafana Cloud · live"


def test_grafana_public_url_renders_card_without_snapshot(monkeypatch, tmp_path):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    public_url = "https://example.grafana.net/public-dashboards/no-snapshot"
    monkeypatch.setenv("GRAFANA_PUBLIC_URL", f"  {public_url}  ")

    data = dash.collect(empty_root)
    assert data["grafana_snapshot"] is None
    page = dash.render(data)

    card_html = _extract_grafana_card(page)
    assert f'href="{public_url}"' in card_html
    assert "<img " not in card_html
    assert f'<a class="stack-link" href="{public_url}"' in page

    # Also verify when drift reports are present but the snapshot is unavailable.
    drift_data = dash.collect(dash.ROOT)
    drift_data["grafana_snapshot"] = None
    drift_page = dash.render(drift_data)
    drift_card_html = _extract_grafana_card(drift_page)
    assert f'href="{public_url}"' in drift_card_html
    assert "<img " not in drift_card_html


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_grafana_missing_or_empty_preserves_existing_behavior(monkeypatch, tmp_path, env_value):
    monkeypatch.delenv("MS_LINK_GRAFANA", raising=False)
    if env_value is None:
        monkeypatch.delenv("GRAFANA_PUBLIC_URL", raising=False)
    else:
        monkeypatch.setenv("GRAFANA_PUBLIC_URL", env_value)

    page = dash.render(dash.collect(dash.ROOT))
    card_html = _extract_grafana_card(page)
    assert "Prometheus metrics from the Docker Compose stack; open http://localhost:3000 while it runs." in card_html
    assert "data:image/jpeg;base64," in card_html
    assert "Grafana Cloud" not in card_html
    assert f'<a class="stack-link" href="{dash.DEFAULT_GRAFANA_URL}"' in page

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    empty_page = dash.render(dash.collect(empty_root))
    assert "Live service metrics (Grafana)" not in empty_page


def test_grafana_sidebar_preserves_ms_link_grafana_fallback(monkeypatch):
    fallback_url = "http://192.168.1.20:3000"
    monkeypatch.delenv("GRAFANA_PUBLIC_URL", raising=False)
    monkeypatch.setenv("MS_LINK_GRAFANA", fallback_url)

    page = dash.render(dash.collect(dash.ROOT))
    assert f'<a class="stack-link" href="{fallback_url}"' in page
    assert "Local · port 3000" in page


def test_grafana_public_url_rejects_non_http_scheme(monkeypatch):
    monkeypatch.setenv("GRAFANA_PUBLIC_URL", "javascript:alert(1)")
    assert dash.grafana_public_url() is None
    page = dash.render(dash.collect(dash.ROOT))
    assert "javascript:alert(1)" not in page


def test_page_has_live_layer_hooks():
    """The published page polls the live API and GitHub Actions; these ids are what the script updates."""
    page = dash.render(dash.collect(dash.ROOT))
    for hook in ('id="live-pill"', 'id="lv-status"', 'id="lv-latency"', 'id="lv-model"', 'id="lv-commit"', 'id="lv-spark"',
                 f'data-api="{dash.LIVE_API}"', "setInterval(pollApi,30000)", "visibilitychange"):
        assert hook in page, hook


def test_aif360_card_is_rendered_from_saved_report():
    page = dash.render(dash.collect(dash.ROOT))
    assert 'id="aif360"' in page and "AIF360 group fairness" in page
    assert "Equal opportunity difference" in page and "Disparate impact" in page
    assert "Age 20–39 vs Age 40+" in page and "Women vs Men" in page
    assert "7.1% vs 84.7%" in page  # v2 recall, ages 20-39 vs 40+, 2021-23 holdout
    assert 'href="#aif360"' in page


def test_aif360_card_absent_without_report():
    assert dash.aif360_card(None) == "" and dash.aif360_card({"results": []}) == ""


def test_v3_release_is_reflected_on_the_dashboard():
    """models/model_info.json says v3 is served; the page must not claim v2 is still the champion."""
    page = dash.render(dash.collect(dash.ROOT))
    assert dash.served_version(dash.collect(dash.ROOT)) == "3"
    assert "v3 released; v2 kept for rollback" in page
    assert "Released: v3 serves since 1 Dec 2026; v2 kept for rollback" in page
    assert "Team decision: keep v2 as champion" not in page
    assert "champion stays v2" not in page


def _governance_root(tmp_path, pending):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "governance.md").write_text(
        "## Release decision — challenger v3\n\n**Approved by:** A, B, C and D on 28 November 2026.\n\n"
        "## Release decision — v3 released, 1 December 2026\n\n"
        "**Approved by:** A and C on 1 December 2026.\n\n"
        f"**Pending confirmation:** {pending}\n\n## Trigger threshold review\n", encoding="utf-8")
    return tmp_path


def test_v3_release_waits_for_pending_confirmations(tmp_path):
    data = dash.collect(_governance_root(tmp_path, "B and D."))
    stage = next(s for s in dash.stages(data) if s["id"] == "governance")
    assert data["v3_release"]["pending"] and stage["status"] == dash.WARN
    assert "Awaiting confirmation: B and D" in stage["facts"]


def test_v3_release_is_approved_when_nothing_is_pending(tmp_path):
    data = dash.collect(_governance_root(tmp_path, "`none`."))
    stage = next(s for s in dash.stages(data) if s["id"] == "governance")
    assert not data["v3_release"]["pending"] and stage["status"] == dash.PASS
    assert stage["headline"] == "v3 release approved by the team"
