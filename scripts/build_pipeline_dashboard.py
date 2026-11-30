"""Build one HTML page that shows the health of the whole MLOps pipeline.

It reads the evidence files the pipeline already produces (validation report,
model comparison, quality gate, registry metadata, drift, trigger, retraining,
governance) and renders a stage-by-stage dashboard. Missing files are shown as
"not available" instead of failing, so the page can be built anywhere.

    python -m scripts.build_pipeline_dashboard                    # offline (CI)
    python -m scripts.build_pipeline_dashboard --live --registry  # also query the live API and MLflow

Output: reports/pipeline_dashboard/index.html — one self-contained file (charts are
inline SVG, the Grafana snapshot is embedded), git-ignored and uploaded by CI.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/Rishi799/health-wellness-mlops"
LIVE_API = "https://health-wellness-api.onrender.com"
MLFLOW_API = "https://dagshub.com/Rishi799/health-wellness-mlops.mlflow/api/2.0/mlflow"
MLFLOW_UI = "https://dagshub.com/Rishi799/health-wellness-mlops.mlflow"
MODEL_NAME = "cardiometabolic-risk-model"
GRAFANA_SNAPSHOT = "reports/phase3/screenshots/01-overall-dashboard.png"
DAGSHUB_URL = "https://dagshub.com/Rishi799/health-wellness-mlops"

DEFAULT_GRAFANA_URL = "http://localhost:3000"


def _valid_http_url(raw: str | None) -> str | None:
    """Return a stripped http(s) URL if valid, otherwise None."""
    url = (raw or "").strip()
    if not url:
        return None
    parsed = urllib.parse.urlparse(url)
    return url if parsed.scheme in ("http", "https") and parsed.netloc else None


def grafana_public_url() -> str | None:
    """Return the configured public Grafana URL from GRAFANA_PUBLIC_URL, or None."""
    return _valid_http_url(os.environ.get("GRAFANA_PUBLIC_URL"))


# Every external link on the dashboard, in one place. Override any entry with an
# environment variable, e.g.  MS_LINK_GRAFANA=http://192.168.1.20:3000
LINKS = {
    "repo": REPO_URL,
    "dagshub": DAGSHUB_URL,
    "dagshub_data": f"{DAGSHUB_URL}/src/main/data",
    "dagshub_experiments": f"{DAGSHUB_URL}/experiments",
    "dagshub_models": f"{DAGSHUB_URL}/models",
    "mlflow": MLFLOW_UI,
    "mlflow_models": f"{MLFLOW_UI}/#/models/{MODEL_NAME}",
    "api": LIVE_API,
    "api_docs": f"{LIVE_API}/docs",
    "api_local": "http://localhost:8000",
    "grafana": DEFAULT_GRAFANA_URL,
}
LINKS.update({k: os.environ[f"MS_LINK_{k.upper()}"].rstrip("/") for k in LINKS if os.environ.get(f"MS_LINK_{k.upper()}")})
_IMPORT_GRAFANA_PUBLIC_URL = grafana_public_url()
if _IMPORT_GRAFANA_PUBLIC_URL:
    LINKS["grafana"] = _IMPORT_GRAFANA_PUBLIC_URL


def _resolve_grafana_public_url(d: dict) -> str | None:
    if "grafana_public_url" in d:
        return _valid_http_url(d.get("grafana_public_url"))
    return grafana_public_url()


def _grafana_sidebar_link(d: dict) -> tuple[str, str]:
    """Return (url, subtitle) for the Grafana entry in the MLOps stack sidebar."""
    public_url = _resolve_grafana_public_url(d)
    if public_url:
        return public_url, "Grafana Cloud · live"
    ms_link = os.environ.get("MS_LINK_GRAFANA", "").strip().rstrip("/")
    if ms_link:
        return ms_link, "Local · port 3000"
    fallback = LINKS["grafana"]
    if _IMPORT_GRAFANA_PUBLIC_URL and fallback == _IMPORT_GRAFANA_PUBLIC_URL:
        fallback = DEFAULT_GRAFANA_URL
    return fallback, "Local · port 3000"

PASS, WARN, FAIL, INFO, MISSING = "pass", "warn", "fail", "info", "missing"


# ------------------------------------------------------------------ reading evidence
def load_json(root: Path, rel: str):
    try:
        return json.loads((root / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_csv(root: Path, rel: str) -> list[dict]:
    try:
        with (root / rel).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def read_text(root: Path, rel: str) -> str:
    try:
        return (root / rel).read_text(encoding="utf-8")
    except OSError:
        return ""


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def fetch_json(url: str, timeout: float = 60):  # the free Render instance can take ~1 min to wake
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed HTTPS URLs
            return json.loads(response.read().decode("utf-8"))
    except Exception:  # network is optional; any failure means "not reachable"
        return None


def fetch_registry() -> list[dict] | None:
    """Registered versions with aliases from the public DagsHub MLflow API (read-only)."""
    model = fetch_json(f"{MLFLOW_API}/registered-models/get?name={MODEL_NAME}")
    versions = fetch_json(f"{MLFLOW_API}/model-versions/search?filter=name%3D%27{MODEL_NAME}%27")
    if not model or not versions:
        return None
    aliases = {}
    for alias in model.get("registered_model", {}).get("aliases", []):
        aliases.setdefault(str(alias["version"]), []).append(alias["alias"])
    rows = [{"version": str(v["version"]), "run_id": v.get("run_id", ""), "status": v.get("status", ""),
             "aliases": aliases.get(str(v["version"]), [])} for v in versions.get("model_versions", [])]
    return sorted(rows, key=lambda r: int(r["version"]))


def snapshot_data_uri(root: Path, rel: str = GRAFANA_SNAPSHOT, width: int = 1100) -> str | None:
    """Downscaled JPEG of the Grafana screenshot, embedded so the page is one file."""
    path = root / rel
    if not path.exists():
        return None
    try:
        from PIL import Image
        image = Image.open(path).convert("RGB")
        image.thumbnail((width, width * 2))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=80, optimize=True)
        data = buffer.getvalue()
    except Exception:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def post_json(url: str, body: dict, timeout: float = 60):
    try:
        request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed HTTPS URL
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def fetch_mlflow_runs() -> list[dict] | None:
    """Active runs of the model-comparison experiment (public, read-only MLflow API)."""
    result = post_json(f"{MLFLOW_API}/runs/search", {"experiment_ids": ["1"], "max_results": 50, "run_view_type": "ACTIVE_ONLY"})
    if not result:
        return None
    runs = []
    for run in result.get("runs", []):
        info, rdata = run.get("info", {}), run.get("data", {})
        metrics = {m["key"]: m["value"] for m in rdata.get("metrics", [])}
        params = {p["key"]: p["value"] for p in rdata.get("params", [])}
        tags = {t["key"]: t["value"] for t in rdata.get("tags", [])}
        start, end = info.get("start_time"), info.get("end_time")
        runs.append({"run_id": info.get("run_id", ""), "name": info.get("run_name") or tags.get("mlflow.runName", ""),
                     "status": info.get("status", ""), "start": start, "seconds": (end - start) / 1000 if start and end else None,
                     "metrics": metrics, "params": params, "commit": tags.get("git_commit", "")})
    return sorted(runs, key=lambda r: -(r["metrics"].get("roc_auc") or 0))


def fetch_ci_runs(limit: int = 12) -> list[dict] | None:
    """Recent GitHub Actions workflow runs (public API, unauthenticated)."""
    result = fetch_json(f"https://api.github.com/repos/Rishi799/health-wellness-mlops/actions/runs?per_page={limit}")
    if not result or "workflow_runs" not in result:
        return None
    runs = []
    for r in result["workflow_runs"]:
        started, updated = r.get("run_started_at"), r.get("updated_at")
        seconds = None
        try:
            seconds = (datetime.fromisoformat(updated.replace("Z", "+00:00")) - datetime.fromisoformat(started.replace("Z", "+00:00"))).total_seconds()
        except Exception:
            pass
        runs.append({"name": r.get("name"), "title": r.get("display_title"), "branch": r.get("head_branch"), "event": r.get("event"),
                     "status": r.get("status"), "conclusion": r.get("conclusion"), "sha": (r.get("head_sha") or "")[:7],
                     "started": started, "seconds": seconds, "url": r.get("html_url"), "number": r.get("run_number")})
    return runs


def parse_dvc_stages(root: Path) -> list[dict]:
    try:
        import yaml
        stages_def = (yaml.safe_load(read_text(root, "dvc.yaml")) or {}).get("stages", {})
    except Exception:
        return []
    rows = []
    for name, spec in stages_def.items():
        spec = spec or {}
        outs = [o if isinstance(o, str) else next(iter(o)) for o in spec.get("outs", [])]
        rows.append({"name": name, "cmd": spec.get("cmd", ""), "deps": len(spec.get("deps", [])), "outs": outs,
                     "cycle": "2021–23" if "2021" in name or name.startswith("production") else "2017–18"})
    return rows


def export_simulator(root: Path):
    """Champion coefficients for the playground's offline fallback.

    The served model is median/most-frequent imputation, standard scaling, one-hot
    encoding and logistic regression, so the browser can reproduce /predict exactly.
    The export is checked against the real model and dropped if it does not match.
    """
    model_path, info_path = root / "models/model.skops", root / "models/model_info.json"
    if not model_path.exists() or not info_path.exists():
        return None
    try:
        import math
        import sys
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import pandas as pd
        from src.api.predictor import Predictor
        pred = Predictor(model_path, info_path)
        pred.load()
        pre, clf = pred.model.named_steps["preprocessing"], pred.model.named_steps["classifier"]
        cols = {name: list(c) for name, _, c in pre.transformers_ if name in ("numeric", "categorical")}
        num, cat = pre.named_transformers_["numeric"], pre.named_transformers_["categorical"]
        imp, sc = num.named_steps["imputer"], num.named_steps["scaler"]
        cimp, enc = cat.named_steps["imputer"], cat.named_steps["onehot"]

        def plain(v):
            return v.item() if hasattr(v, "item") else v
        sim = {"version": pred.model_version, "threshold": float(pred.model_info.get("decision_threshold", 0.5)),
               "intercept": float(clf.intercept_[0]), "coef": [float(c) for c in clf.coef_[0]],
               "numeric": [{"name": n, "median": float(imp.statistics_[i]), "mean": float(sc.mean_[i]), "scale": float(sc.scale_[i])}
                           for i, n in enumerate(cols["numeric"])],
               "categorical": [{"name": n, "fill": plain(cimp.statistics_[i]), "categories": [plain(c) for c in enc.categories_[i]]}
                               for i, n in enumerate(cols["categorical"])]}
        if len(sim["coef"]) != len(sim["numeric"]) + sum(len(c["categories"]) for c in sim["categorical"]):
            return None

        def score(row):
            z, k = sim["intercept"], 0
            for f in sim["numeric"]:
                v = row.get(f["name"])
                z += sim["coef"][k] * (((f["median"] if v is None else v) - f["mean"]) / f["scale"])
                k += 1
            for f in sim["categorical"]:
                v = row.get(f["name"])
                v = f["fill"] if v is None else v
                for c in f["categories"]:
                    z += sim["coef"][k] * (1.0 if str(c) == str(v) or (isinstance(c, float) and c == v) else 0.0)
                    k += 1
            return 1 / (1 + math.exp(-z))
        for preset in PLAYGROUND_PRESETS.values():
            row = {f: preset["values"].get(f) for f in pred.features}
            real = float(pred.model.predict_proba(pd.DataFrame([{k: (float("nan") if v is None else v) for k, v in row.items()}])[pred.features])[0, 1])
            if abs(real - score(row)) > 1e-6:
                return None
        return sim
    except Exception:
        return None


def collect(root: Path, live: bool = False, registry: bool = False, api_url: str = LIVE_API) -> dict:
    """Gather every stage's status and key facts from the evidence files."""
    data = {"generated": datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC"), "commit": git_commit(root)}

    validation = load_json(root, "reports/validation_2017-2018.json")
    data["validation"] = None
    data["adults"] = None
    if validation:
        tables = validation.get("reports", [])
        data["validation"] = {"passed": bool(validation.get("passed")),
                              "checks": sum(int(t.get("n_checks", 0)) for t in tables),
                              "failed": sum(int(t.get("n_failed", 0)) for t in tables),
                              "tables": [(t.get("schema"), t.get("rows"), t.get("n_checks"), t.get("n_failed")) for t in tables]}
        merged = next((t for t in tables if t.get("schema") == "merged"), None)
        data["adults"] = merged.get("rows") if merged else None

    data["models"] = sorted(load_csv(root, "reports/model_comparison.csv"),
                            key=lambda r: float(r.get("roc_auc") or 0), reverse=True)
    data["model_info"] = load_json(root, "models/model_info.json")
    data["quality"] = load_json(root, "reports/model_quality.json")
    data["batches"] = load_json(root, "reports/drift/batch_results.json") or []
    data["full_performance"] = load_json(root, "reports/drift/full_production/performance.json")
    data["live_loop"] = load_json(root, "reports/drift/live_loop/verification.json")
    data["sensitivity"] = load_json(root, "reports/retraining/trigger_sensitivity.json")
    data["promotion"] = load_json(root, "reports/retraining/promotion_decision.json")
    data["comparison"] = load_json(root, "reports/retraining/comparison.json")
    data["fairlearn"] = {
        (period, model): load_json(root, f"reports/fairness/{model}_{year}.json")
        for period, year in (("2021–23", "2021"), ("2017–18", "2017"))
        for model in ("champion", "challenger")
    }
    data["shap"] = {
        model: load_json(root, f"reports/explanations/{model}/shap_summary.json")
        for model in ("champion", "challenger")
    }
    data["aif360"] = load_json(root, "reports/fairness/aif360_summary.json")
    data["drift_demo"] = load_json(root, "reports/drift/demo/demo_summary.json")

    governance = read_text(root, "docs/governance.md")
    match = re.search(r"\*\*Approved by:\*\*\s*(.+?)\n\n", governance, re.S)
    data["approval"] = " ".join(match.group(1).split()) if match else None
    data["governance_doc"] = bool(governance)
    release = re.search(r"## Release decision — v3 released.*?(?=\n## )", governance, re.S)
    data["v3_release"] = None
    if release:
        text = release.group(0)
        approved = re.search(r"\*\*Approved by:\*\*\s*(.+?)(?:\n\s*\n|\Z)", text, re.S)
        waiting = re.search(r"\*\*Pending confirmation:\*\*\s*(.+?)(?:\n\s*\n|\Z)", text, re.S)
        waiting_text = " ".join(waiting.group(1).split()).strip("`. ") if waiting else ""
        data["v3_release"] = {
            "approved": " ".join(approved.group(1).split()) if approved else None,
            "waiting": None if waiting_text.lower() in ("", "none") else waiting_text,
        }
        data["v3_release"]["pending"] = not data["v3_release"]["approved"] or bool(data["v3_release"]["waiting"])
    data["model_card"] = bool(read_text(root, "docs/model_card.md"))
    data["ci_monitoring"] = "monitor_batch" in read_text(root, ".github/workflows/ci.yml")
    data["cd_workflow"] = bool(read_text(root, ".github/workflows/cd.yml"))
    data["dashboard_json"] = (root / "monitoring/grafana/dashboards/health-wellness-api.json").exists()
    data["grafana_snapshot"] = snapshot_data_uri(root)
    data["grafana_public_url"] = grafana_public_url()
    data["simulator"] = export_simulator(root)
    data["roc_png"] = snapshot_data_uri(root, "reports/figures/ml_roc_curve.png", 900)
    data["calibration_png"] = snapshot_data_uri(root, "reports/figures/calibration.png", 900)
    data["validation_raw"] = validation
    data["validation_2021"] = load_json(root, "reports/validation_2021-2023.json")
    data["training"] = load_json(root, "reports/retraining/training.json")
    data["dvc_stages"] = parse_dvc_stages(root)
    data["drift_sets"] = {}
    for name in ("batch_01", "batch_02", "batch_03", "batch_04", "batch_05", "batch_06", "batch_shifted",
                 "full_production", "negative_control", "live_loop"):
        summary = load_json(root, f"reports/drift/{name}/drift_summary.json")
        if summary:
            data["drift_sets"][name] = summary
    data["flags"] = {"live": live, "registry": registry}
    data["mode"] = "file"

    data["live"] = None
    if live:
        health, info = fetch_json(f"{api_url}/health"), fetch_json(f"{api_url}/model-info")
        data["live"] = {"health": health, "info": info, "url": api_url}
    data["registry"] = fetch_registry() if registry else None
    data["mlflow_runs"] = fetch_mlflow_runs() if registry else None
    data["ci_runs"] = fetch_ci_runs() if live else None
    return data


# ------------------------------------------------------------------ stage summaries
def fmt(value, digits=3):
    return "—" if value is None else f"{float(value):.{digits}f}"


def stages(d: dict) -> list[dict]:
    """One entry per pipeline stage: status, headline, facts, evidence files."""
    out = []
    v = d.get("validation")
    out.append({"id": "data", "name": "Data & versioning", "short": "Data", "phase": 1,
                "status": INFO if d.get("adults") else MISSING,
                "headline": f"{d['adults']:,} adults (NHANES 2017–18)" if d.get("adults") else "not available",
                "facts": ["15 CDC survey files per cycle, versioned with DVC on DagsHub",
                          "Release tag data-v1; dvc.lock fingerprints every output",
                          "NHANES 2021–23 added in Phase 3 as production data"],
                "evidence": ["dvc.yaml", "dvc.lock", "data/raw/nhanes.dvc"]})
    out.append({"id": "validation", "name": "Data validation", "short": "Validation", "phase": 1,
                "status": (PASS if v["passed"] and not v["failed"] else FAIL) if v else MISSING,
                "headline": f"{v['checks']} checks · {v['failed']} failed" if v else "not available",
                "facts": [f"{name}: {rows:,} rows, {checks} checks" for name, rows, checks, _ in (v["tables"] if v else [])][:5],
                "evidence": ["reports/validation_2017-2018.json", "src/data/validate.py"]})
    models = d.get("models") or []
    best = models[0] if models else None
    out.append({"id": "training", "name": "Training & experiments", "short": "Training", "phase": 1,
                "status": INFO if best else MISSING,
                "headline": f"{len(models)} models compared; best is {best['model']}" if best else "not available",
                "facts": ["Same preprocessing pipeline and test set for every model",
                          "Every run tracked in MLflow with parameters, metrics and Git commit",
                          "Chosen on ROC-AUC and recall, not accuracy"],
                "evidence": ["reports/model_comparison.csv", "src/models/compare_models.py"]})
    info, promo, reg = d.get("model_info"), d.get("promotion"), d.get("registry")
    if reg:
        reg_facts = [f"v{r['version']}" + (f" ({', '.join(r['aliases'])})" if r["aliases"] else "") +
                     f", run {r['run_id'][:8]}" for r in reg]
    else:
        reg_facts = []
        if info:
            reg_facts.append(f"v{info['model_version']} (champion), run {str(info.get('source_run_id', ''))[:8]}")
        if promo and promo.get("registration"):
            r = promo["registration"]
            reg_facts.append(f"v{r['version']} ({r['alias']}), run {str(r['source_run_id'])[:8]}")
    out.append({"id": "registry", "name": "Model registry & versioning", "short": "Registry", "phase": 2,
                "status": PASS if info else MISSING,
                "headline": f"{info['model_name']}, champion v{info['model_version']}" if info else "not available",
                "facts": reg_facts + ["One Docker image per commit on GHCR; Git tag per release"],
                "evidence": ["models/model_info.json", "reports/retraining/promotion_decision.json"]})
    q = d.get("quality")
    warns = [c["check"] for c in (q or {}).get("checks", []) if c["status"] == "WARN"]
    passed = bool(q and q.get("passed"))
    out.append({"id": "quality", "name": "Quality gate", "short": "Quality gate", "phase": 2,
                "status": (WARN if warns else PASS) if passed else (FAIL if q else MISSING),
                "headline": ("Passed" + (f" with {len(warns)} warning" + ("s" if len(warns) > 1 else "") if warns else "")) if passed else ("Failed" if q else "not available"),
                "facts": [f"{c['check'].replace('_', ' ')}: {c['status'].lower()}" + (f" ({fmt(c['value'])})" if isinstance(c['value'], (int, float)) and not isinstance(c['value'], bool) else "")
                          for c in (q or {}).get("checks", []) if c["check"] in ("roc_auc", "recall", "auc_improvement", "brier_score", "no_leakage")] +
                         [f"{w} (reported, issue #25)" for w in warns],
                "evidence": ["reports/model_quality.json", "src/models/quality_gate.py"]})
    out.append({"id": "cicd", "name": "CI/CD", "short": "CI/CD", "phase": 2,
                "status": PASS if d.get("cd_workflow") else MISSING,
                "headline": "Every change tested, every merge deployed",
                "facts": ["Required checks: data checks and tests; Docker image builds and starts",
                          "CI: DVC rebuild, tests, quality gate, Docker smoke test",
                          "CD after CI on main: GHCR image, Render deploy, live commit verified",
                          "Monitoring and this dashboard rebuilt on every CI run" if d.get("ci_monitoring") else "Monitoring step not configured"],
                "evidence": [".github/workflows/ci.yml", ".github/workflows/cd.yml"]})
    live = d.get("live")
    health = (live or {}).get("health") or {}
    live_info = (live or {}).get("info") or {}
    out.append({"id": "deployment", "name": "Deployment (live API)", "short": "Deployment", "phase": 2,
                "status": (PASS if health.get("status") == "healthy" else FAIL) if live else INFO,
                "headline": (f"{health.get('status', 'unreachable')}, model v{health.get('model_version', '?')}, commit {str(live_info.get('service_git_commit', '?'))[:7]}"
                             if live else "not checked (build with --live)"),
                "facts": ["FastAPI /health, /model-info and /predict; invalid input returns HTTP 422",
                          "Docker image runs as a non-root user with a read-only model",
                          "Rollback to a previous image rehearsed on 10 November"],
                "evidence": ["src/api/main.py", "Dockerfile", "docs/render-deployment.md"]})
    batches = {b["batch"]: b for b in d.get("batches", [])}
    full = batches.get("full_production")
    out.append({"id": "monitoring", "name": "Monitoring & drift", "short": "Monitoring", "phase": 3,
                "status": WARN if full and full.get("drifted", 0) / 21 >= 0.3 else (PASS if full else MISSING),
                "headline": f"{full['drifted']} of 21 inputs drift on 2021–23 data" if full else "not available",
                "facts": ([f"Induced drift batch: {batches['batch_shifted']['drifted']} of 21 inputs, prediction drift {'yes' if batches['batch_shifted']['prediction_drift'] else 'no'}"] if "batch_shifted" in batches else []) +
                         ([f"Negative control: {batches['negative_control']['drifted']} of 21 (no false alarm)"] if "negative_control" in batches else []) +
                         ([f"Live loop: {d['live_loop']['traffic']['200']:,} API predictions logged and checked"] if d.get("live_loop") else []) +
                         ["Prometheus metrics and Grafana dashboard for the live service" if d.get("dashboard_json") else "Grafana dashboard not found"],
                "evidence": ["reports/drift/batch_results.json", "reports/drift/live_loop/verification.json"]})
    perf = d.get("full_performance")
    out.append({"id": "degradation", "name": "Degradation check", "short": "Degradation", "phase": 3,
                "status": (WARN if perf["recall"] < 0.827 else PASS) if perf else MISSING,
                "headline": f"ROC-AUC {fmt(perf['roc_auc'])}, recall {fmt(perf['recall'])} on 2021–23" if perf else "not available",
                "facts": ["Original test set: ROC-AUC 0.850, recall 0.827",
                          ("Still above the ROC-AUC floor of 0.80" if perf["roc_auc"] >= 0.80 else "Below the ROC-AUC floor of 0.80") if perf else ""],
                "evidence": ["reports/drift/full_production/performance.json"]})
    fired = [b for b in d.get("batches", []) if b.get("retrain_needed")]
    out.append({"id": "trigger", "name": "Retraining trigger", "short": "Trigger", "phase": 3,
                "status": WARN if fired else (PASS if d.get("batches") else MISSING),
                "headline": f"Retraining requested on {len(fired)} of {len(d.get('batches', []))} checks" if d.get("batches") else "not available",
                "facts": ["Fires on drift ≥ 30%, recall < 0.777 or ROC-AUC < 0.80",
                          "Review recommends a 50% drift cutoff, pending a team change" if d.get("sensitivity") else "",
                          "The trigger starts a review; it never deploys a model"],
                "evidence": ["src/monitoring/retrain_trigger.py", "reports/retraining/trigger_sensitivity.json"]})
    out.append({"id": "challenger", "name": "Challenger vs champion", "short": "Challenger", "phase": 3,
                "status": INFO if promo else MISSING,
                "headline": ("v3 released; v2 kept for rollback" if served_version(d) == "3" else
                             ("v3 is eligible; champion stays v2" if promo.get("promote") else "champion stays v2")) if promo else "not available",
                "facts": ([f"Later holdout ROC-AUC: v2 {fmt(promo['values']['champion_new_auc'])}, v3 {fmt(promo['values']['challenger_new_auc'])}",
                           f"Later holdout recall: v2 {fmt(promo['values']['champion_new_recall'])}, v3 {fmt(promo['values']['challenger_new_recall'])}",
                           f"Served model: v{served_version(d)}" + (" since 1 Dec 2026 (PR #60)" if served_version(d) == "3" else "")] if promo else []),
                "evidence": ["reports/retraining/comparison.json", "reports/retraining/promotion_decision.json"]})
    out.append({"id": "governance", "name": "Governance", "short": "Governance", "phase": 3,
                "status": (WARN if (d.get("v3_release") or {}).get("pending") else PASS) if d.get("approval") else (WARN if d.get("governance_doc") else MISSING),
                "headline": (_v3_headline(d.get("v3_release")) if d.get("v3_release") else "Release decision approved by the team") if d.get("approval")
                            else ("Approval pending" if d.get("governance_doc") else "not available"),
                "facts": ([f"First review (keep v2) approved by {d['approval']}"] if d.get("approval") else []) +
                         _v3_facts(d.get("v3_release")) +
                         ["Model card, Fairlearn subgroup review and SHAP explanations",
                          "A person approves every model change in a reviewed pull request"],
                "evidence": ["docs/governance.md", "docs/model_card.md"]})
    return out


# ------------------------------------------------------------------ presentation helpers
SYMBOL = {PASS: "✓", WARN: "!", FAIL: "✕", INFO: "i", MISSING: "?"}
WORD = {PASS: "Pass", WARN: "Needs review", FAIL: "Fail", INFO: "Info", MISSING: "No evidence"}
esc = html.escape

ICONS = {  # 24x24 stroke icons in a minimal line style
    "overview": '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
    "pipeline": '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/><path d="M6 8.5v3a3 3 0 0 0 3 3h6a3 3 0 0 1 3 3"/><circle cx="18" cy="6" r="2.5"/><path d="M8.5 6h7"/>',
    "quality": '<path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6z"/><path d="m9 12 2 2 4-4"/>',
    "performance": '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/>',
    "drift": '<path d="M2 12c2-3 4-3 6 0s4 3 6 0 4-3 6 0"/><path d="M2 18c2-3 4-3 6 0s4 3 6 0 4-3 6 0"/><path d="M2 6c2-3 4-3 6 0s4 3 6 0 4-3 6 0"/>',
    "experiments": '<path d="M9 3h6"/><path d="M10 3v6L4.5 18.5A1.5 1.5 0 0 0 5.8 21h12.4a1.5 1.5 0 0 0 1.3-2.5L14 9V3"/><path d="M7 15h10"/>',
    "registry": '<path d="M21 8 12 3 3 8l9 5z"/><path d="m3 13 9 5 9-5"/><path d="m3 18 9 5 9-5" opacity=".0"/>',
    "cicd": '<path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/>',
    "reports": '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/><path d="M8 13h8M8 17h5"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
    "refresh": '<path d="M21 12a9 9 0 0 1-15.5 6.2L3 16"/><path d="M3 12A9 9 0 0 1 18.5 5.8L21 8"/><path d="M21 3v5h-5M3 21v-5h5"/>',
    "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>',
    "external": '<path d="M14 3h7v7"/><path d="M10 14 21 3"/><path d="M21 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "play": '<circle cx="12" cy="12" r="9"/><path d="m10 8.5 5.5 3.5-5.5 3.5z"/>',
    "dagshub": '<path d="M12 3v6"/><circle cx="12" cy="11" r="2"/><path d="M12 13v8M5 8l5 3M19 8l-5 3"/>',
    "mlflow": '<path d="M4 19V5"/><path d="M4 19h16"/><path d="m7 15 3-4 3 2 5-6"/>',
    "docs": '<path d="M4 4h10l6 6v10H4z"/><path d="M14 4v6h6"/><path d="M8 14h8M8 17h5"/>',
    "grafana": '<path d="M3 12h3l2-6 4 12 2-6h7"/>',
    "github": '<path d="M9 19c-4 1.5-4-2-6-2.5m12 4.5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1-.3-3.3 1.3a11.4 11.4 0 0 0-6 0C6.9 2.8 5.8 3.1 5.8 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4.4 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21"/>',
    "logo": '<path d="M2 12h4l2-5 4 10 2-5h8"/>',
}


def icon(name: str, size: int = 18) -> str:
    return (f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')


def tip(text: str) -> str:
    return f'<span class="tipicon" tabindex="0" data-tip="{esc(text)}">{icon("info", 14)}</span>'


def empty_state(title: str, hint: str) -> str:
    return f'<div class="empty"><strong>{esc(title)}</strong><span>{esc(hint)}</span></div>'


def card(title: str, body: str, sub: str = "", extra_class: str = "", info: str = "", takeaway: str = "",
         anchor: str = "") -> str:
    head = (f'<div class="card-head"><h3>{esc(title)}{tip(info) if info else ""}</h3>'
            + (f'<p class="takeaway">{esc(takeaway)}</p>' if takeaway else "")
            + (f'<p class="sub">{esc(sub)}</p>' if sub else "") + "</div>")
    ident = f' id="{esc(anchor)}"' if anchor else ""
    return f'<section class="card {extra_class}"{ident}>{head}{body}</section>'


def pct(value, digits=0):
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def nice_date(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return str(iso)


def duration(seconds) -> str:
    if seconds is None:
        return "—"
    seconds = int(round(seconds))
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


DATASET_NAMES = {"batch_shifted": "Induced drift", "negative_control": "Negative control", "full_production": "All 2021–23 data",
                 "live_loop": "Live API log", **{f"batch_0{i}": f"Batch 0{i}" for i in range(1, 10)}}


# ------------------------------------------------------------------ charts (inline SVG, theme-aware)
def hbar_chart(rows, series, max_value=1.0, ticks=(0, 0.25, 0.5, 0.75, 1.0), fmt="{:.2f}", label_w=170,
               width=1040, row_h=34, threshold=None, threshold_label=""):
    """rows: [(label, [values])]; series: [(name, css_class_or_callable)]."""
    plot_w = width - label_w - 60
    bar_h = max(9, (row_h - 12) / len(series))
    height = 30 + len(rows) * row_h + 8
    x = lambda v: label_w + plot_w * (max(0.0, v) / max_value)  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="22" y2="{height - 6}"/>'
                   f'<text class="axis" x="{x(t):.1f}" y="14" text-anchor="middle">{esc(fmt.format(t))}</text>')
    for i, (label, values) in enumerate(rows):
        top = 28 + i * row_h
        out.append(f'<text class="cat" x="{label_w - 12}" y="{top + row_h / 2 - 2:.1f}" text-anchor="end" dominant-baseline="middle">{esc(label)}</text>')
        for j, value in enumerate(values):
            if value is None:
                continue
            cls = series[j][1](value) if callable(series[j][1]) else series[j][1]
            y = top + 2 + j * bar_h
            out.append(f'<rect class="bar {cls}" x="{label_w}" y="{y:.1f}" width="{max(2, x(value) - label_w):.1f}" height="{bar_h - 3:.1f}" rx="2" '
                       f'data-tip="{esc(label)} · {esc(series[j][0])}: {esc(fmt.format(value))}"/>')
            if not (value == 0 and any(v == 0 for v in values[:j] if v is not None)):
                out.append(f'<text class="val" x="{x(value) + 6:.1f}" y="{y + (bar_h - 3) / 2:.1f}" dominant-baseline="middle">{esc(fmt.format(value))}</text>')
    if threshold is not None:
        out.append(f'<line class="limit" x1="{x(threshold):.1f}" x2="{x(threshold):.1f}" y1="22" y2="{height - 6}"/>'
                   f'<text class="limit-label" x="{x(threshold) + 5:.1f}" y="{height - 10}">{esc(threshold_label)}</text>')
    out.append("</svg>")
    return "".join(out)


def line_chart(labels, series, y_min=0.0, y_max=1.0, ticks=(0, 0.25, 0.5, 0.75, 1.0), fmt="{:.2f}", width=1040, height=300,
               threshold=None, threshold_label=""):
    """series: [(name, css_class, [values])]."""
    left, right, top, bottom = 52, 20, 16, 34
    pw, ph = width - left - right, height - top - bottom
    xs = [left + (pw * i / max(1, len(labels) - 1)) for i in range(len(labels))]
    y = lambda v: top + ph * (1 - (v - y_min) / (y_max - y_min))  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                   f'<text class="axis" x="{left - 8}" y="{y(t):.1f}" text-anchor="end" dominant-baseline="middle">{esc(fmt.format(t))}</text>')
    for xi, label in zip(xs, labels):
        out.append(f'<text class="axis" x="{xi:.1f}" y="{height - 12}" text-anchor="middle">{esc(label)}</text>')
    if threshold is not None:
        out.append(f'<line class="limit" x1="{left}" x2="{width - right}" y1="{y(threshold):.1f}" y2="{y(threshold):.1f}"/>'
                   f'<text class="limit-label" x="{width - right - 4}" y="{y(threshold) - 6:.1f}" text-anchor="end">{esc(threshold_label)}</text>')
    for name, cls, values in series:
        pts = [(xi, y(v)) for xi, v in zip(xs, values) if v is not None]
        out.append(f'<polyline class="line {cls}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        for (xi, yi), label, v in zip(pts, labels, values):
            out.append(f'<circle class="pt {cls}" cx="{xi:.1f}" cy="{yi:.1f}" r="4" data-tip="{esc(label)} · {esc(name)}: {esc(fmt.format(v))}"/>')
    out.append("</svg>")
    return "".join(out)


def donut(parts, center_value, center_label, size=170):
    """parts: [(label, value, css_class)]."""
    total = sum(v for _, v, _ in parts) or 1
    r, c = 62, size / 2
    circumference = 2 * 3.14159265 * r
    offset = 0.0
    out = [f'<svg class="donut" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img">',
           f'<circle cx="{c}" cy="{c}" r="{r}" class="donut-track"/>']
    for label, value, cls in parts:
        length = circumference * value / total
        out.append(f'<circle cx="{c}" cy="{c}" r="{r}" class="donut-seg {cls}" stroke-dasharray="{length:.2f} {circumference - length:.2f}" '
                   f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 {c} {c})" data-tip="{esc(label)}: {value:,} ({value / total:.1%})"/>')
        offset += length
    out.append(f'<text x="{c}" y="{c - 4}" text-anchor="middle" class="donut-value">{esc(center_value)}</text>'
               f'<text x="{c}" y="{c + 16}" text-anchor="middle" class="donut-label">{esc(center_label)}</text></svg>')
    return "".join(out)


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i class="sw {cls}"></i>{esc(name)}</span>' for name, cls in items) + "</div>"


def heatmap(row_labels, col_labels, matrix, threshold=0.1, vmax=0.4):
    head = "".join(f'<th scope="col">{esc(c)}</th>' for c in col_labels)
    body = ""
    for label, row in zip(row_labels, matrix):
        cells = ""
        for col, value in zip(col_labels, row):
            if value is None:
                cells += '<td class="hm-cell hm-na">—</td>'
                continue
            level = min(1.0, value / vmax)
            flag = " hm-hot" if value >= threshold else ""
            cells += (f'<td class="hm-cell{flag}" style="--lvl:{level:.2f}" data-tip="{esc(label)} · {esc(col)}: distance {value:.3f}'
                      f'{" (drifted)" if value >= threshold else ""}">{value:.2f}</td>')
        body += f'<tr><th scope="row">{esc(label)}</th>{cells}</tr>'
    return f'<div class="table-wrap"><table class="heatmap"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# ------------------------------------------------------------------ pages
NAV = [("overview", "Overview", "overview"), ("drift", "Drift monitoring", "drift"),
       ("pipeline", "End-to-end flow", "pipeline"), ("data-quality", "Data quality", "quality"), ("experiments", "Experiments", "experiments"),
       ("performance", "Model performance", "performance"), ("registry", "Model registry", "registry"),
       ("playground", "API Playground", "play"), ("cicd", "CI/CD", "cicd"), ("reports", "Reports", "reports"), ("settings", "Settings", "settings")]
NAV_GROUPS = [("Monitor", ["overview", "drift"]), ("Pipeline", ["pipeline", "data-quality", "experiments"]),
              ("Models", ["performance", "registry", "playground"]), ("Operations", ["cicd", "reports", "settings"])]


def worst(*statuses):
    for level in (FAIL, WARN, MISSING, INFO, PASS):
        if level in statuses:
            return level
    return MISSING


def stepper(d, items) -> str:
    """Persistent six-step lifecycle bar; each step shows real status and links to its page."""
    by = {s["id"]: s for s in items}
    v, q, info = d.get("validation"), d.get("quality"), d.get("model_info")
    models = d.get("models") or []
    live = (d.get("live") or {}).get("health") or {}
    full = d.get("drift_sets", {}).get("full_production")
    steps = [
        ("data-quality", "Data ingest", f"{d['adults']:,} adults" if d.get("adults") else "no data", worst(by["data"]["status"]) if "data" in by else MISSING,
         "15 NHANES survey files are cleaned, merged and versioned with DVC."),
        ("data-quality", "Data quality", f"{v['checks'] - v['failed']}/{v['checks']} checks" if v else "no report", by.get("validation", {}).get("status", MISSING),
         "Every table must pass Pandera validation before the train/test split exists."),
        ("experiments", "Training", f"{len(models)} models" if models else "no runs", by.get("training", {}).get("status", MISSING),
         "The validated split trains seven models with one shared preprocessing pipeline."),
        ("performance", "Evaluation gates", f"ROC-AUC {fmt(q['values']['roc_auc'])}" if q else "no gate", by.get("quality", {}).get("status", MISSING),
         "The best model must clear ROC-AUC ≥ 0.80 and recall ≥ 0.75; subgroup warnings are reported."),
        ("registry", "Registry", f"Champion v{info['model_version']}" if info else "none", by.get("registry", {}).get("status", MISSING),
         "Only a gate-passing model is registered; a reviewed decision moves the champion alias."),
        ("drift", "Live API & drift", (f"{pct(full['share_drifted_features'])} drift" if full else "no drift report") + (" · API up" if live.get("status") == "healthy" else ""),
         worst(by.get("deployment", {}).get("status", MISSING), by.get("monitoring", {}).get("status", MISSING)),
         "The champion serves the live API; production inputs are checked for drift and may trigger retraining."),
    ]
    cells = "".join(
        f'<a class="step {status}" href="#{page}" data-step="{i}" data-page-link="{page}" data-caption="{esc(caption)}">'
        f'<span class="step-num">{i}</span><span class="step-text"><span class="step-name">{esc(name)}</span>'
        f'<span class="step-value">{esc(value)}</span></span><span class="step-state" aria-label="{WORD[status]}">{"" if status == INFO else SYMBOL[status]}</span></a>'
        for i, (page, name, value, status, caption) in enumerate(steps, 1))
    return (f'<nav class="stepper" aria-label="End-to-end pipeline"><div class="steps">{cells}</div>'
            f'<p class="step-caption" id="step-caption">{esc(steps[0][4])}</p></nav>')


def kpi(label, value, note="", status="", info="", kid=""):
    badge = f'<span class="dot-status {status}"></span>' if status else ""
    id_attr = f' id="{esc(kid)}"' if kid else ""
    return (f'<div class="kpi"{id_attr}><div class="kpi-label">{badge}{esc(label)}{tip(info) if info else ""}</div>'
            f'<div class="kpi-value">{esc(value)}</div><div class="kpi-note">{esc(note)}</div></div>')


def stage_card(s):
    facts = "".join(f"<li>{esc(str(f))}</li>" for f in s["facts"] if f)
    ev = "".join(f'<a href="{REPO_URL}/blob/main/{esc(p)}" target="_blank" rel="noopener">{esc(p)}</a>' for p in s["evidence"])
    return (f'<article class="stage" id="{s["id"]}" data-status="{s["status"]}"><div class="stage-top">'
            f'<span class="status-chip {s["status"]}">{SYMBOL[s["status"]]} {WORD[s["status"]]}</span>'
            f'<span class="phase-chip">Phase {s["phase"]}</span></div><h4>{esc(s["name"])}</h4>'
            f'<p class="stage-headline">{esc(s["headline"])}</p><ul>{facts}</ul><div class="evidence">{ev}</div></article>')


def pipeline_flow(items):
    """Compact stage stepper grouped by phase."""
    out = ['<div class="flow" role="list">']
    for phase, label in ((1, "Development"), (2, "Production"), (3, "Monitoring & governance")):
        steps = "".join(f'<a role="listitem" class="flow-step {s["status"]}" href="#{s["id"]}" data-tip="{esc(s["name"])}: {WORD[s["status"]]}">'
                        f'<span class="flow-dot">{SYMBOL[s["status"]]}</span><span class="flow-name">{esc(s["short"])}</span></a>'
                        for s in items if s["phase"] == phase)
        out.append(f'<div class="flow-phase"><div class="flow-phase-label">Phase {phase} · {label}</div><div class="flow-steps">{steps}</div></div>')
    out.append("</div>")
    return "".join(out)


def live_service_card(d) -> str:
    """Live service tiles. Filled at build time, then kept current by the browser (see JS: live layer)."""
    live = d.get("live") or {}
    h, i = live.get("health") or {}, live.get("info") or {}
    ok = h.get("status") == "healthy"
    status = (PASS if ok else FAIL) if live else INFO
    commit = str(i.get("service_git_commit") or "")[:7]
    tiles = "".join([
        kpi("API status", h.get("status", "unreachable") if live else "—", "checked at build" if live else "waiting for the browser",
            status, "Live /health of the deployed API. The page re-checks it every 30 seconds while open.", kid="lv-status"),
        kpi("Response time", "—", "measured from your browser", INFO,
            "Round-trip time of the /health request from this browser, including network.", kid="lv-latency"),
        kpi("Serving model", f"v{h['model_version']}" if h.get("model_version") else "—", str(i.get("model_name") or "cardiometabolic-risk-model"),
            PASS if ok else INFO, "Model version the live API is serving right now.", kid="lv-model"),
        kpi("Deployed commit", commit or "—", "service build on Render", PASS if commit else INFO,
            "Git commit of the running API container, from /model-info.", kid="lv-commit"),
    ])
    spark = ('<div class="live-spark"><svg id="lv-spark" viewBox="0 0 600 64" preserveAspectRatio="none" role="img" '
             'aria-label="Response time of the live API over this session"></svg>'
             '<small id="lv-spark-note">Response-time history appears here while this page is open.</small></div>')
    return card("Live service", f'<div class="kpi-grid kpi-4">{tiles}</div>{spark}',
                "Polled from your browser every 30 s · CI runs every 2 min. Pauses while the tab is hidden.", extra_class="live-card")


def _v3_headline(rel: dict) -> str:
    if not rel.get("approved"):
        return "v3 release: approvals to record"
    return "v3 release approved; confirmations pending" if rel.get("waiting") else "v3 release approved by the team"


def _v3_facts(rel) -> list[str]:
    if not rel:
        return []
    facts = [f"v3 release (1 Dec 2026) approved by {rel['approved']}" if rel.get("approved")
             else "v3 released on 1 Dec 2026; approvals not yet recorded in governance.md"]
    if rel.get("waiting"):
        facts.append(f"Awaiting confirmation: {rel['waiting']}")
    return facts


def page_overview(d, items):
    counts = {k: sum(1 for s in items if s["status"] == k) for k in (PASS, WARN, FAIL, INFO, MISSING)}
    q, v, info = d.get("quality"), d.get("validation"), d.get("model_info")
    best = (d.get("models") or [None])[0]
    sets = d.get("drift_sets", {})
    full = sets.get("full_production")
    runs = d.get("mlflow_runs")
    training = d.get("training") or {}
    status = FAIL if counts[FAIL] else (WARN if counts[WARN] else PASS)
    kpis = "".join([
        kpi("Pipeline status", "Failing" if counts[FAIL] else "Healthy", f"{counts[PASS]} pass · {counts[WARN]} to review · {counts[FAIL]} failing", status,
            "Worst status across the 12 pipeline stages. Amber stages are warnings the pipeline reports on purpose."),
        kpi("ROC-AUC", fmt(q["values"]["roc_auc"]) if q else "—", "champion, 1,108-person test set", PASS if q else MISSING,
            "How well the model ranks at-risk people above others (0.5 = random, 1 = perfect). Gate: ≥ 0.80."),
        kpi("Recall", fmt(q["values"]["recall"]) if q else "—", "share of at-risk adults caught", PASS if q else MISSING,
            "Of all truly at-risk people in the test set, the share the model flags. Gate: ≥ 0.75."),
        kpi("Data quality", f"{(v['checks'] - v['failed']) / v['checks']:.0%}" if v and v["checks"] else "—",
            f"{v['checks'] - v['failed']} of {v['checks']} checks passed" if v else "not available", PASS if v and not v["failed"] else (FAIL if v else MISSING),
            "Share of Pandera validation checks that passed on the training cycle."),
        kpi("Data drift", pct(full["share_drifted_features"]) if full else "—", f"{len(full['drifted_features'])} of 21 inputs, 2021–23 data" if full else "not available",
            WARN if full and full["dataset_drift"] else (PASS if full else MISSING),
            "Share of the 21 model inputs whose distribution moved away from the training data. Dataset drift at ≥ 30%."),
        kpi("Model version", f"v{info['model_version']}" if info else "—", "champion in the MLflow registry", PASS if info else MISSING,
            "Version served by the live API." + (" v2 is kept for rollback." if served_version(d) == "3" else " v3 exists as a reviewed challenger.")),
        kpi("Last training", nice_date(training.get("date"))[:11] if training else "—", "challenger v3 trained" if training else "not available", INFO if training else MISSING,
            "Most recent model training run recorded in reports/retraining/training.json."),
        kpi("Experiments", str(len(runs)) if runs else str(len(d.get("models") or [])), "MLflow runs" if runs else "models compared",
            INFO if (runs or d.get("models")) else MISSING, "Runs in the model-comparison experiment on DagsHub MLflow."),
    ])
    attention = [s for s in items if s["status"] in (WARN, FAIL)]
    attention_html = "".join(f'<a class="row-link" href="#{s["id"]}"><span class="status-chip {s["status"]}">{SYMBOL[s["status"]]} {WORD[s["status"]]}</span>'
                             f'<span><strong>{esc(s["name"])}</strong><small>{esc(s["headline"])}</small></span></a>' for s in attention) \
        or empty_state("Nothing needs review", "All stages passed.")
    events = []
    if info and info.get("export_date"):
        events.append((info["export_date"], f"Champion v{info['model_version']} exported for serving", "registry"))
    if training.get("date"):
        events.append((training["date"], "Challenger v3 trained on 2017–18 + 2021–23 data", "experiments"))
    if full and full.get("date"):
        events.append((full["date"], f"Drift check on 2021–23 data: {len(full['drifted_features'])} of 21 inputs drifted", "drift"))
    if d.get("live_loop") and d["live_loop"].get("verified_at"):
        events.append((d["live_loop"]["verified_at"], f"Live loop verified: {d['live_loop']['traffic']['200']:,} API predictions monitored", "drift"))
    if d.get("quality") and d["quality"].get("date"):
        events.append((d["quality"]["date"], "Quality gate passed with 1 warning", "performance"))
    for run in (d.get("ci_runs") or [])[:3]:
        state = (run["conclusion"] or run["status"] or "").replace("_", " ")
        events.append((run["started"], f"{run['name']} #{run['number']}: {state} on {run['branch']}", "cicd"))
    events.sort(key=lambda e: str(e[0]), reverse=True)
    events_html = "".join(f'<li><time>{esc(nice_date(t))}</time><a href="#{page}">{esc(text)}</a></li>' for t, text, page in events[:8]) \
        or "<li>" + empty_state("No dated events", "Evidence files carry no timestamps.") + "</li>"
    quick = "".join(f'<a class="quick" href="#{pid}">{icon(ic)}<span>{esc(name)}</span></a>' for pid, name, ic in NAV[1:9])
    return (f'{live_service_card(d)}<div class="kpi-grid">{kpis}</div>'
            f'{card("Pipeline", pipeline_flow(items), "Select a stage to open its evidence.")}'
            f'<div class="grid-2">{card("Needs review", attention_html, "Warnings and failures reported by the pipeline.")}'
            f'{card("Recent activity", f"<ul class=timeline>{events_html}</ul>", "From evidence-file timestamps" + (" and GitHub Actions." if d.get("ci_runs") else "."))}</div>'
            f'{card("Go to", f"<div class=quick-grid>{quick}</div>")}')


def page_pipeline(d, items):
    filt = ('<div class="toolbar" role="group" aria-label="Filter stages">'
            + "".join(f'<button type="button" class="chip-btn{" on" if k == "all" else ""}" data-filter="{k}">{esc(label)}</button>'
                      for k, label in (("all", "All stages"), (PASS, "Pass"), (WARN, "Needs review"), (INFO, "Info"), (FAIL, "Fail"))) + "</div>")
    cards = "".join(stage_card(s) for s in items)
    stages = d.get("dvc_stages") or []
    if stages:
        rows = "".join(f'<tr><td><code>{esc(s["name"])}</code></td><td>{esc(s["cycle"])}</td><td class="mono-cell">{esc(s["cmd"])}</td>'
                       f'<td class="num">{s["deps"]}</td><td>{esc(", ".join(s["outs"]))}</td></tr>' for s in stages)
        dvc = (f'<div class="table-wrap"><table><thead><tr><th>Stage</th><th>Cycle</th><th>Command</th><th class="num">Inputs</th><th>Outputs</th></tr></thead>'
               f'<tbody>{rows}</tbody></table></div><p class="note">Stage run times are not recorded by DVC; <code>dvc repro</code> reruns only stages whose inputs changed, and CI fails if <code>dvc.lock</code> would change.</p>')
    else:
        dvc = empty_state("dvc.yaml not found", "Run from the repository root.")
    return (f'{card("Pipeline flow", pipeline_flow(items), "Twelve stages from raw data to the governed release.")}'
            f'{card("Stages", filt + f"<div class=stage-grid>{cards}</div>", "Every number is read from the evidence file linked on the stage.")}'
            f'{card("DVC data pipeline", dvc, f"{len(stages)} stages defined in dvc.yaml.")}')


def page_data_quality(d):
    raw, v = d.get("validation_raw"), d.get("validation")
    if not raw or not v:
        return card("Data quality", empty_state("Validation report not available", "Run python -m src.data.validate --cycle 2017-2018."))
    tables = raw.get("reports", [])
    by_type = {}
    for t in tables:
        for c in t.get("checks", []):
            key = re.sub(r"\[.*\]", "", c["check"])
            by_type.setdefault(key, [0, 0])
            by_type[key][0] += 1
            by_type[key][1] += c["status"] != "passed"
    v21 = d.get("validation_2021")
    v21_checks = sum(int(t.get("n_checks", 0)) for t in (v21 or {}).get("reports", []))
    v21_failed = sum(int(t.get("n_failed", 0)) for t in (v21 or {}).get("reports", []))
    kpis = "".join([
        kpi("Checks passed", f"{v['checks'] - v['failed']}/{v['checks']}", "2017–18 training cycle", PASS if not v["failed"] else FAIL),
        kpi("Tables validated", str(len(tables)), "people, body, lifestyle, mental, merged", INFO),
        kpi("Adults in training data", f"{d['adults']:,}" if d.get("adults") else "—", "after merge and checks", INFO),
        kpi("2021–23 cycle", f"{v21_checks - v21_failed}/{v21_checks}" if v21 else "—", "production data checks", PASS if v21 and not v21_failed else (MISSING if not v21 else FAIL)),
    ])
    trows = "".join(f'<tr><td><strong>{esc(t["schema"])}</strong></td><td class="num">{t["rows"]:,}</td><td class="num">{t["columns"]}</td>'
                    f'<td class="num">{t["n_checks"]}</td><td class="num">{t["n_failed"]}</td>'
                    f'<td><span class="status-chip {PASS if t["passed"] else FAIL}">{SYMBOL[PASS if t["passed"] else FAIL]} {"Passed" if t["passed"] else "Failed"}</span></td></tr>'
                    for t in tables)
    table_html = (f'<div class="table-wrap"><table><thead><tr><th>Table</th><th class="num">Rows</th><th class="num">Columns</th>'
                  f'<th class="num">Checks</th><th class="num">Failed</th><th>Status</th></tr></thead><tbody>{trows}</tbody></table></div>')
    merged = next((t for t in tables if t["schema"] == "merged"), None)
    missing_html = ""
    if merged and merged.get("pct_missing"):
        miss = sorted(((k, val / 100) for k, val in merged["pct_missing"].items() if val), key=lambda kv: -kv[1])
        missing_html = hbar_chart([(k, [val]) for k, val in miss], [("Missing", lambda val: "s-warn" if val >= 0.3 else "s-navy")],
                                  max_value=max(0.5, max(val for _, val in miss)), ticks=(0, 0.1, 0.2, 0.3, 0.4, 0.5), fmt="{:.0%}",
                                  label_w=170, width=560, row_h=24) if miss else empty_state("No missing values", "Every column is complete.")
    full = d.get("drift_sets", {}).get("full_production")
    compare = ""
    if full and full.get("missing_fractions"):
        mf = sorted(full["missing_fractions"].items(), key=lambda kv: -max(kv[1]["reference"], kv[1]["current"]))
        mf = [(k, val) for k, val in mf if val["reference"] or val["current"]][:12]
        compare = hbar_chart([(k, [val["reference"], val["current"]]) for k, val in mf], [("Training 2017–18", "s-navy"), ("Production 2021–23", "s-indigo")],
                             max_value=max(0.5, max(max(val.values()) for _, val in mf)), ticks=(0, 0.1, 0.2, 0.3, 0.4, 0.5), fmt="{:.0%}", label_w=180) \
            + legend([("Training 2017–18", "s-navy"), ("Production 2021–23", "s-indigo")])
    type_rows = sorted(by_type.items(), key=lambda kv: -kv[1][0])
    type_chart = hbar_chart([(k.replace("_", " "), [n]) for k, (n, _) in type_rows], [("Checks", "s-indigo")],
                            max_value=max(n for _, (n, _) in type_rows), ticks=(0,), fmt="{:.0f}", label_w=150, width=560, row_h=24)
    col_stats = {}
    for t in tables:
        for c in t.get("checks", []):
            entry = col_stats.setdefault(c["column"], {"tables": set(), "checks": 0, "failed": 0, "kinds": set()})
            entry["tables"].add(t["schema"])
            entry["checks"] += 1
            entry["failed"] += c["status"] != "passed"
            entry["kinds"].add(re.sub(r"\[.*\]", "", c["check"]).replace("_", " "))
    merged_missing = (merged or {}).get("pct_missing", {})
    crow = "".join(f'<tr data-search="{esc(col.lower())}"><td><code>{esc(col)}</code></td><td>{esc(", ".join(sorted(e["tables"])))}</td>'
                   f'<td class="num">{e["checks"] - e["failed"]}/{e["checks"]}</td><td class="num">{merged_missing.get(col, 0):.1f}%</td>'
                   f'<td>{esc(", ".join(sorted(e["kinds"])))}</td></tr>' for col, e in sorted(col_stats.items()))
    search = (f'<label class="search">{icon("search", 16)}<input type="search" placeholder="Filter columns" data-filter-table="col-table" aria-label="Filter columns"></label>')
    col_table = (f'{search}<div class="table-wrap"><table id="col-table"><thead><tr><th>Column</th><th>Tables</th><th class="num">Checks passed</th>'
                 f'<th class="num">Missing (merged)</th><th>Check types</th></tr></thead><tbody>{crow}</tbody></table></div>')
    return (f'<div class="kpi-grid kpi-4">{kpis}</div>'
            f'{card("Validation by table", table_html, "Pandera schemas; any failure stops the DVC pipeline before the split.")}'
            f'<div class="grid-2">{card("Missing values by column", missing_html, "Merged 2017–18 table; amber at 30% or more. The model imputes missing values.")}'
            f'{card("Checks by type", type_chart, "Range, type, uniqueness (duplicates), survey-code and completeness checks.")}</div>'
            f'{card("Missingness: training vs production", compare or empty_state("No comparison available", "Run the drift check on 2021–23 data."), "Share of missing values per input, 2017–18 training data against 2021–23 data.")}'
            f'{card("Feature-level checks", col_table, f"{len(col_stats)} columns checked across all tables.")}')


def gate_card(label, value, limit, lower_is_better=False, scale=1.0, note=""):
    ok = value <= limit if lower_is_better else value >= limit
    fill = min(100.0, 100 * value / scale)
    mark = min(100.0, 100 * limit / scale)
    rule = f"≤ {limit:.2f}" if lower_is_better else f"≥ {limit:.2f}"
    return (f'<div class="gate {PASS if ok else FAIL}"><div class="gate-top"><span class="gate-label">{esc(label)}</span>'
            f'<span class="status-chip {PASS if ok else FAIL}">{SYMBOL[PASS if ok else FAIL]} {"Gate passed" if ok else "Gate failed"}</span></div>'
            f'<div class="gate-value mono">{value:.3f}</div><div class="gate-rule mono">required {esc(rule)}{(" · " + esc(note)) if note else ""}</div>'
            f'<div class="bar-track" role="img" aria-label="{esc(label)} {value:.3f}, threshold {limit:.2f}">'
            f'<span class="bar-fill" style="width:{fill:.1f}%"></span><span class="bar-mark" style="left:{mark:.1f}%" data-tip="Threshold {limit:.2f}"></span></div></div>')


def served_version(d) -> str:
    """Model version in models/model_info.json, i.e. the one baked into the served image."""
    return str((d.get("model_info") or {}).get("model_version", "2"))


def version_labels(d) -> dict:
    """Role-aware labels for the two compared models (v2 and v3)."""
    if served_version(d) == "3":
        return {"champion": "v2 (rollback)", "challenger": "v3 (served)"}
    return {"champion": "Champion v2", "challenger": "Challenger v3"}


def fairlearn_card(reports, labels_by_model=None):
    model_names = labels_by_model or {"champion": "Champion v2", "challenger": "Challenger v3"}
    labels = {"1": "Men", "2": "Women"}
    models = ("champion", "challenger")
    tables = []
    for period in ("2021–23", "2017–18"):
        pair = [reports.get((period, model)) for model in models]
        if not all(pair):
            continue
        rows = []
        for field in ("sex", "age"):
            groups = [{g["group"]: g for g in report[field]["groups"]} for report in pair]
            for group in dict.fromkeys([*groups[0], *groups[1]]):
                label = labels.get(group, "Age 80+" if group == "80" else f"Age {group}")
                cells = []
                for by_group in groups:
                    values = by_group.get(group, {})
                    interval = values.get("recall_ci95_wilson")
                    ci = "–".join(pct(limit, 1) for limit in interval) if interval else "—"
                    cells.append(
                        f'<td class="num">{values.get("positives", "—")}</td>'
                        f'<td class="num">{pct(values.get("recall"), 1)}</td>'
                        f'<td class="num">{ci}</td>'
                        f'<td class="num">{pct(values.get("precision"), 1)}</td>'
                        f'<td class="num">{pct(values.get("selection_rate"), 1)}</td>'
                    )
                rows.append(f'<tr><th scope="row">{esc(label)}</th>{"".join(cells)}</tr>')
        headers = "".join(f'<th scope="col">{name}</th>'
                          for name in ("Positives", "Recall", "95% CI", "Precision", "Selection rate"))
        gaps = ". ".join(
            f'{field.capitalize()}: {pct(pair[0][field]["recall_difference"], 1)} vs '
            f'{pct(pair[1][field]["recall_difference"], 1)}' for field in ("sex", "age")
        )
        tables.append(
            f'<details{" open" if not tables else ""}><summary>{period} holdout</summary>'
            f'<p>Recall gaps (v2 then v3): {gaps}.</p>'
            '<div class="table-wrap"><table><thead><tr><th rowspan="2" scope="col">Group</th>'
            f'<th colspan="5" scope="colgroup">{esc(model_names["champion"])}</th><th colspan="5" scope="colgroup">{esc(model_names["challenger"])}</th></tr>'
            f'<tr>{headers}{headers}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></details>'
        )
    if not tables:
        return ""
    return card("Fairlearn subgroup comparison", "".join(tables),
                "Sex and age groups on matched holdouts at the 0.50 decision threshold. "
                "Positive counts and 95% Wilson intervals show how much evidence supports each recall estimate.",
                anchor="fairlearn")


AIF360_ROWS = [
    ("disparate_impact", "Disparate impact", "ratio of flag rates · 1 = parity · common range 0.8–1.25"),
    ("statistical_parity_difference", "Statistical parity difference", "flag-rate gap · 0 = parity"),
    ("equal_opportunity_difference", "Equal opportunity difference", "recall gap · 0 = parity"),
    ("average_odds_difference", "Average odds difference", "mean of recall and false-alarm gaps"),
    ("false_negative_rate_difference", "False negative rate difference", "miss-rate gap · 0 = parity"),
]


def aif360_card(report):
    """AI Fairness 360 group metrics, champion vs challenger, for sex and age."""
    if not report or not report.get("results"):
        return ""
    results = {(r["model"], r["holdout"]): r for r in report["results"]}
    models = [m for m in ("champion", "challenger") if any(k[0] == m for k in results)]
    names = {"champion": "v2", "challenger": "v3"}
    tables = []
    for holdout, label in (("2021", "2021–23 later holdout"), ("2017", "2017–18 original holdout")):
        cols = [(attr, m) for attr in ("sex", "age") for m in models if (m, holdout) in results]
        if not cols:
            continue
        first = results[(cols[0][1], holdout)]["attributes"]
        head = ("<tr><th rowspan=\"2\" scope=\"col\">Measure</th>"
                + "".join(f'<th colspan="{sum(1 for a, _ in cols if a == attr)}" scope="colgroup">'
                          f'{esc(first[attr]["compared_group"])} vs {esc(first[attr]["reference_group"])}</th>'
                          for attr in ("sex", "age") if any(a == attr for a, _ in cols))
                + "</tr><tr>" + "".join(f'<th scope="col" class="num">{names[m]}</th>' for _, m in cols) + "</tr>")
        rows = []
        for key, title, hint in AIF360_ROWS:
            cells = []
            for attr, m in cols:
                a = results[(m, holdout)]["attributes"][attr]
                value = a["metrics"][key]
                flag = key in a["outside_reference_range"]
                cells.append(f'<td class="num{" aif-out" if flag else ""}"'
                             f'{" data-tip=" + chr(34) + "Outside the common reference range" + chr(34) if flag else ""}>'
                             f'{"—" if value is None else (f"{value:.2f}" if key == "disparate_impact" else f"{value:+.2f}")}</td>')
            rows.append(f'<tr><th scope="row">{esc(title)}<br><small>{esc(hint)}</small></th>{"".join(cells)}</tr>')
        recall = "".join(
            f'<td class="num">{pct(results[(m, holdout)]["attributes"][attr]["compared"]["true_positive_rate"], 1)} vs '
            f'{pct(results[(m, holdout)]["attributes"][attr]["reference"]["true_positive_rate"], 1)}</td>' for attr, m in cols)
        counts = "".join(
            f'<td class="num">{results[(m, holdout)]["attributes"][attr]["compared"]["positives"]} vs '
            f'{results[(m, holdout)]["attributes"][attr]["reference"]["positives"]}</td>' for attr, m in cols)
        rows.append(f'<tr><th scope="row">Recall<br><small>compared vs reference group</small></th>{recall}</tr>')
        rows.append(f'<tr><th scope="row">At-risk people<br><small>evidence behind each recall</small></th>{counts}</tr>')
        tables.append(f'<details{" open" if not tables else ""}><summary>{label}</summary>'
                      f'<div class="table-wrap"><table class="aif-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div></details>')
    if not tables:
        return ""
    later = [r for r in report["results"] if r["holdout"] == "2021"]
    sex_ok = [names[r["model"]] for r in later if not r["attributes"]["sex"]["outside_reference_range"]]
    age_out = all(r["attributes"]["age"]["outside_reference_range"] for r in later)
    takeaway = (f'Sex: {" and ".join(sex_ok) or "neither model"} within the common ranges on 2021–23 data. '
                + ("Age 20–39: both models are far from parity on every measure — the known gap tracked in issue #25." if age_out and later
                   else ""))
    return card("AIF360 group fairness", "".join(tables)
                + '<p class="note">Highlighted cells fall outside common reading conventions (ratio 0.8–1.25, gaps within ±0.10). '
                  'They are not project release gates. Flag-rate measures also reflect real differences in how common '
                  'the condition is in each group; the recall gap (equal opportunity) is the screening-relevant one.</p>',
                f'IBM AI Fairness 360 {esc(str(report.get("aif360_version", "")))} metrics at the 0.50 threshold. '
                'Favourable outcome = flagged at risk. Women compared with men; adults aged 20–39 compared with 40+.',
                takeaway=takeaway.strip(), anchor="aif360")


def shap_card(reports, labels_by_model=None):
    model_names = labels_by_model or {"champion": "Champion v2", "challenger": "Challenger v3"}
    if not all(reports.get(model) for model in ("champion", "challenger")):
        return ""
    champion, challenger = (reports[model] for model in ("champion", "challenger"))
    values = {}
    for model_index, report in enumerate((champion, challenger)):
        for feature in report["features"]:
            scores = values.setdefault(feature["feature"], [None, None])
            scores[model_index] = feature["mean_absolute_shap"]
    ranked = sorted(values.items(), key=lambda item: max(value or 0 for value in item[1]), reverse=True)
    rows = [(feature.replace("_", " "), scores) for feature, scores in ranked]
    series = [(model_names["champion"], "s-navy"), (model_names["challenger"], "s-indigo")]
    table_rows = "".join(f'<tr><th scope="row">{esc(feature)}</th>'
                         f'<td class="num">{fmt(scores[0])}</td><td class="num">{fmt(scores[1])}</td></tr>'
                         for feature, scores in rows)
    body = (hbar_chart(rows[:10], series, row_h=44) + legend(series)
            + '<details><summary>All feature values</summary><div class="table-wrap"><table>'
            f'<thead><tr><th scope="col">Feature</th><th scope="col">{esc(model_names["champion"])}</th>'
            f'<th scope="col">{esc(model_names["challenger"])}</th></tr></thead>'
            f'<tbody>{table_rows}</tbody></table></div></details>')
    return card("SHAP feature importance", body,
                f'Top 10 inputs by mean absolute SHAP in {champion["units"]}, from '
                f'{champion["sample_rows"]:,} v2 and {challenger["sample_rows"]:,} v3 examples. '
                'Larger values indicate greater influence on the model score.',
                anchor="shap")


def page_performance(d):
    q, models = d.get("quality"), d.get("models") or []
    if not q and not models:
        return card("Model performance", empty_state("No evaluation results", "Run src.models.compare_models and the quality gate."))
    blocks = []
    champ = next((m for m in models if m["model"] == "Logistic Regression"), None)
    if q:
        vals = q["values"]
        young = next((g for g in q.get("subgroups", []) if g["field"] == "age" and g["group"] == "20-39"), None)
        if young and young["recall"] < 0.60:
            caught = round(young["recall"] * young["positives"])
            blocks.append(f'<div class="alert" role="alert"><span class="alert-icon">!</span><div><strong>Attention: recall drops to '
                          f'{young["recall"]:.0%} for ages 20–39</strong> — the model caught {caught} of {young["positives"]} at-risk young adults '
                          f'(warning level 0.60). <a href="#subgroup-recall">See recall by group</a> · '
                          f'<a href="{REPO_URL}/issues/25" target="_blank" rel="noopener">Issue #25</a></div></div>')
        blocks.append('<div class="gates">' + gate_card("ROC-AUC", vals["roc_auc"], 0.80, note="ranking quality")
                      + gate_card("Recall", vals["recall"], 0.75, note="at-risk people caught")
                      + gate_card("Brier score", vals["brier_score"], 0.20, lower_is_better=True, scale=0.4, note="calibration, lower is better") + "</div>")
        secondary = [("Precision", vals["precision"], "flagged people who are truly at risk"),
                     ("F1-score", float(champ["f1"]) if champ else None, "balance of precision and recall"),
                     ("Accuracy", float(champ["accuracy"]) if champ else None, "not used for selection; the Dummy model scores 0.739")]
        blocks.append('<div class="secondary">' + "".join(
            f'<div class="sec"><span class="sec-label">{esc(name)}{tip(hint)}</span><span class="sec-value mono">{fmt(value)}</span></div>'
            for name, value, hint in secondary) + '<span class="sec-note">Secondary metrics — reported, not used to choose the model.</span></div>')
        n, pos = vals["n"], vals["positives"]
        tp = round(vals["recall"] * pos)
        fp = round(tp / vals["precision"] - tp) if vals["precision"] else 0
        fn, tn = pos - tp, n - pos - fp
        share = lambda k: f"{k / n:.1%} of cohort"  # noqa: E731
        cm = (f'<div class="cm"><div></div><div class="cm-h">Predicted not at risk</div><div class="cm-h">Predicted at risk</div>'
              f'<div class="cm-h side">Actually not at risk<br><span class="mono">{n - pos:,}</span></div>'
              f'<div class="cm-c neutral" data-tip="True negatives"><b class="mono">{tn:,}</b><span>Correctly cleared</span><small class="mono">{share(tn)}</small></div>'
              f'<div class="cm-c warnc" data-tip="False positives"><b class="mono">{fp:,}</b><span>False alarms</span><small class="mono">{share(fp)}</small></div>'
              f'<div class="cm-h side">Actually at risk<br><span class="mono">{pos:,}</span></div>'
              f'<div class="cm-c crit" data-tip="False negatives"><b class="mono">{fn:,}</b><span>Missed</span><small class="mono">{share(fn)}</small></div>'
              f'<div class="cm-c good" data-tip="True positives"><b class="mono">{tp:,}</b><span>Caught</span><small class="mono">{share(tp)}</small></div></div>'
              f'<p class="note">Derived from the saved test-set counts ({n:,} people, {pos} at risk), recall and precision.</p>')
        blocks.append('<div class="grid-2">' + card(
            "Confusion matrix", cm, f"Served champion v{served_version(d)} at threshold 0.5, original 2017–18 test set.",
            takeaway=f"It catches {tp} of {pos} at-risk people ({tp / pos:.1%}) and misses {fn}, at the cost of {fp} false alarms — a trade-off we accept for an awareness tool.")
            + card("Class balance", '<div class="center">' + donut([("At risk", pos, "s-crit"), ("Not at risk", n - pos, "s-slate")], f"{pos / n:.1%}", "at risk")
                   + legend([("At risk", "s-crit"), ("Not at risk", "s-slate")]) + "</div>", "Test cohort.",
                   takeaway=f"Only {pos / n:.1%} of the cohort is at risk, so a model that says 'no one' would still score {(n - pos) / n:.1%} accuracy.") + "</div>")
    if models:
        best = models[0]
        chart = hbar_chart([((m["model"].replace(" Classifier", "") + ("  ★" if m is champ else "")),
                             [float(m["roc_auc"]), float(m["recall"]), float(m["precision"]), float(m["f1"])]) for m in models],
                           [("ROC-AUC", "s-teal"), ("Recall", "s-slate"), ("Precision", "s-slate2"), ("F1", "s-slate3")], row_h=46, label_w=180)
        rows = "".join(f'<tr class="{"champion-row" if m is champ else ""}"><td>{esc(m["model"])}'
                       + (' <span class="badge-champ">Phase 2 winner (v2)</span>' if m is champ else "") + "</td>"
                       + "".join(f'<td class="num" data-v="{float(m[k]):.4f}">{fmt(m[k])}</td>' for k in ("roc_auc", "recall", "precision", "f1", "accuracy"))
                       + "</tr>" for m in models)
        table = (f'<div class="table-wrap"><table class="sortable"><thead><tr><th>Model</th><th class="num" data-sort>ROC-AUC</th><th class="num" data-sort>Recall</th>'
                 f'<th class="num" data-sort>Precision</th><th class="num" data-sort>F1</th><th class="num" data-sort>Accuracy</th></tr></thead><tbody>{rows}</tbody></table></div>')
        toggle = ('<div class="seg view-toggle" role="tablist" aria-label="Comparison view">'
                  '<button type="button" class="on" data-view="chart" role="tab" aria-selected="true">Chart</button>'
                  '<button type="button" data-view="table" role="tab" aria-selected="false">Table</button></div>')
        runner = next((m for m in models[1:] if m["model"] != "Dummy Classifier"), None)
        blocks.append(card("Model comparison", toggle + f'<div class="view" data-view-panel="chart">{chart}'
                           + legend([("ROC-AUC", "s-teal"), ("Recall", "s-slate"), ("Precision", "s-slate2"), ("F1", "s-slate3")]) + "</div>"
                           + f'<div class="view" data-view-panel="table" hidden>{table}<p class="note">Select a column header to sort.</p></div>',
                           "Seven models on the same 1,108-person test set and preprocessing.",
                           takeaway=(f"{best['model']} leads on ROC-AUC ({fmt(best['roc_auc'])}) and recall ({fmt(champ['recall'])}); "
                                     f"{runner['model']} ranks nearly as well but catches far fewer at-risk people (recall {fmt(runner['recall'])}).") if champ and runner else ""))
    if q and q.get("subgroups"):
        names = {"sex=1": "Men", "sex=2": "Women"}
        rows = [(names.get(f'{g["field"]}={g["group"]}', f'Age {g["group"]}' + ("+" if g["group"] == "80" else "")), [g["recall"]]) for g in q["subgroups"]]
        sub = hbar_chart(rows, [("Recall", lambda val: "s-crit" if val < 0.6 else "s-teal")], threshold=0.6, threshold_label="0.60 warning", label_w=120)
        low = [r for r in rows if r[1][0] < 0.6]
        blocks.append(card("Recall by group", sub, "Champion on the 2017–18 test set.", anchor="subgroup-recall",
                           info="Fairness check in the quality gate: recall for each sex and age group should be at least 0.60.",
                           takeaway=(f"Recall holds for men, women and older adults, but falls to {low[0][1][0]:.2f} for {low[0][0].lower()} — tracked as issue #25."
                                     if low else "Every group stays above the 0.60 warning level.")))
    imgs = ""
    if d.get("roc_png") and q:
        imgs += card("ROC curve", f'<figure><img src="{d["roc_png"]}" alt="ROC curve of the champion model"></figure>', "reports/figures/ml_roc_curve.png",
                     takeaway=f"An at-risk person is ranked above a healthy one {q['values']['roc_auc']:.0%} of the time (ROC-AUC {fmt(q['values']['roc_auc'])}).")
    if d.get("calibration_png") and q:
        imgs += card("Calibration", f'<figure><img src="{d["calibration_png"]}" alt="Calibration curve"></figure>', "reports/figures/calibration.png",
                     takeaway=f"Predicted risks run slightly high at the top end, but the Brier score of {fmt(q['values']['brier_score'])} is within the 0.20 limit.")
    if imgs:
        blocks.append(f'<div class="grid-2">{imgs}</div>')
    labels_by_model = version_labels(d)
    blocks.extend((fairlearn_card(d.get("fairlearn", {}), labels_by_model), aif360_card(d.get("aif360")),
                   shap_card(d.get("shap", {}), labels_by_model)))
    return "".join(blocks)


def _grafana_card(d: dict) -> str:
    """Render the Grafana card when a snapshot or public Grafana URL is available."""
    snapshot = d.get("grafana_snapshot")
    public_grafana = _resolve_grafana_public_url(d)
    if not snapshot and not public_grafana:
        return ""
    parts = []
    if public_grafana:
        url = esc(public_grafana)
        parts.append(
            '<ul class="grafana-facts">'
            '<li><strong>Source</strong><span>the deployed API on Render, scraped by Grafana Cloud every minute</span></li>'
            '<li><strong>Panels</strong><span>requests per minute, error rate, latency p50/p95, predictions by risk band, '
            'average risk score, score histogram, serving model version</span></li>'
            '<li><strong>Access</strong><span>public read-only link, no login needed</span></li></ul>'
            f'<div class="card-actions"><a class="btn primary link-btn" href="{url}" target="_blank" rel="noopener">'
            f'{icon("grafana", 16)}<span>Open live Grafana Cloud dashboard</span>{icon("external", 13)}</a></div>'
        )
        sub = "Real traffic from the live API, updating continuously in Grafana Cloud."
        if snapshot:
            parts.append(f'<details class="grafana-local"><summary>Earlier local Grafana run (Docker Compose, simulated traffic)</summary>'
                         f'<figure><img src="{snapshot}" alt="Grafana dashboard with simulated production traffic" loading="lazy"></figure></details>')
    else:
        sub = "Prometheus metrics from the Docker Compose stack; open http://localhost:3000 while it runs."
        if snapshot:
            parts.append(f'<figure><img src="{snapshot}" alt="Grafana dashboard with simulated production traffic" loading="lazy"></figure>')
    return card("Live service metrics (Grafana)", "".join(parts), sub)


def evidently_card(summary):
    methods = summary["methods"]
    threshold = methods["column_threshold"]
    distances = summary["distances"]
    flagged = set(summary["drifted_features"])
    rows = []
    for feature in sorted(summary["missing_fractions"], key=distances.__getitem__, reverse=True):
        missing = summary["missing_fractions"][feature]
        rows.append(
            f'<tr><th scope="row">{esc(feature.replace("_", " "))}</th>'
            f'<td class="num">{fmt(distances[feature])}</td><td>{"Drifted" if feature in flagged else "Stable"}</td>'
            f'<td class="num">{pct(missing["reference"], 1)}</td><td class="num">{pct(missing["current"], 1)}</td></tr>'
        )
    contents = (
        f'<p>Prediction drift: <strong>{"Detected" if summary["prediction_drift"] else "Not detected"}</strong> '
        f'(distance {fmt(distances["prediction"])}, threshold {fmt(threshold, 2)}).</p>'
        f'<label class="search">{icon("search", 16)}<input type="search" placeholder="Filter features" '
        'data-filter-table="evidently-features" aria-label="Filter Evidently features"></label>'
        '<div class="table-wrap"><table id="evidently-features"><thead><tr><th>Input feature</th>'
        '<th>Distance</th><th>Result</th><th>Training missing</th><th>Replay missing</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )
    return card(
        "Evidently results from the API replay", contents,
        f'{summary["reference_rows"]:,} training rows compared with {summary["current_rows"]:,} '
        f'API-logged predictions from champion v{summary["model_version"]}. A feature drifts at {threshold:.2f} '
        f'using {methods["numeric"]} for numeric features and {methods["categorical"]} for categories.',
        takeaway=f'{len(flagged)} of {summary["feature_count"]} features drifted '
                 f'({pct(summary["share_drifted_features"], 1)}). The dataset threshold is {pct(methods["dataset_threshold"])}.',
        anchor="evidently",
    )


def page_drift(d):
    sets, batches = d.get("drift_sets", {}), d.get("batches") or []
    if not sets and not batches:
        return (
            card("Drift monitoring", empty_state("No drift reports", "Run python -m scripts.monitor_batch on a production batch."))
            + _grafana_card(d)
        )
    out = []
    full, shifted, control = sets.get("full_production"), sets.get("batch_shifted"), sets.get("negative_control")
    fired = [b for b in batches if b.get("retrain_needed")]
    out.append('<div class="kpi-grid kpi-4">' + "".join([
        kpi("Dataset drift (2021–23)", pct(full["share_drifted_features"]) if full else "—", f"{len(full['drifted_features'])} of 21 inputs" if full else "not available",
            WARN if full and full["dataset_drift"] else PASS, "Share of inputs whose distance from the training data is at least 0.10."),
        kpi("Prediction drift", ("yes" if full["prediction_drift"] else "no") if full else "—", "probability distribution, 2021–23", PASS if full and not full["prediction_drift"] else WARN),
        kpi("Induced drift detected", pct(shifted["share_drifted_features"]) if shifted else "—", "synthetic stress batch", WARN if shifted else MISSING,
            "A deliberately shifted batch (older, higher BMI and blood pressure) used to prove detection works."),
        kpi("Retraining requests", f"{len(fired)} of {len(batches)}" if batches else "—", "checks that fired the trigger", WARN if fired else PASS),
    ]) + "</div>")
    ordered = [n for n in ("batch_01", "batch_02", "batch_03", "batch_04", "batch_05", "batch_06") if n in {b["batch"] for b in batches}]
    bmap = {b["batch"]: b for b in batches}
    if ordered:
        labels = [DATASET_NAMES[n].replace("Batch ", "B") for n in ordered]
        trend = line_chart(labels, [("Inputs drifted", "s-warn", [bmap[n]["drifted"] / 21 for n in ordered]),
                                    ("ROC-AUC", "s-navy", [bmap[n]["roc_auc"] for n in ordered]),
                                    ("Recall", "s-indigo", [bmap[n]["recall"] for n in ordered])],
                           threshold=0.30, threshold_label="30% drift rule")
        out.append(card("Production batches over time", trend + legend([("Inputs drifted", "s-warn"), ("ROC-AUC", "s-navy"), ("Recall", "s-indigo")]),
                        "Six consecutive 2021–23 batches.",
                        takeaway="Every production batch crosses the 30% drift rule, yet ROC-AUC stays above 0.80 — the population shifted more than the model's ranking did."))
    cols = [n for n in ("batch_01", "batch_02", "batch_03", "batch_04", "batch_05", "batch_06", "full_production", "batch_shifted", "negative_control", "live_loop") if n in sets]
    if cols:
        features = list(next(iter(sets.values()))["distances"].keys())
        order = sorted(features, key=lambda f: -(sets.get("full_production") or sets[cols[0]])["distances"].get(f, 0))
        matrix = [[sets[c]["distances"].get(f) for c in cols] for f in order]
        out.append(card("Feature drift heatmap", heatmap([f.replace("_", " ") for f in order], [DATASET_NAMES[c] for c in cols], matrix)
                        + legend([("Below 0.10", "s-cool"), ("0.10 or more: drifted", "s-hot")]),
                        "Drift distance per input and dataset (Wasserstein for numbers, Jensen–Shannon for categories).",
                        takeaway="Lifestyle, income and blood-pressure inputs drift in every real batch; the induced batch lights up age, BMI and the prediction itself.",
                        info="Distance between the training distribution and each dataset. An input counts as drifted at 0.10 or more."))
    if full:
        dist = sorted(((f, val) for f, val in full["distances"].items() if f != "prediction"), key=lambda kv: -kv[1])
        bars = hbar_chart([(f.replace("_", " "), [val]) for f, val in dist], [("Distance", lambda val: "s-warn" if val >= 0.1 else "s-navy")],
                          max_value=0.4, ticks=(0, 0.1, 0.2, 0.3, 0.4), threshold=0.1, threshold_label="0.10 threshold", label_w=170, row_h=26)
        top3 = ", ".join(f.replace("_", " ") for f, _ in dist[:3])
        out.append(card("Input distances, all 2021–23 data", bars, f"{full['reference_rows']:,} training rows against {full['current_rows']:,} production rows.",
                        takeaway=f"{len(full['drifted_features'])} of 21 inputs cross the 0.10 threshold; the largest shifts are {top3}."))
    perf = d.get("full_performance")
    q = d.get("quality")
    if perf and q:
        deg = hbar_chart([("ROC-AUC", [q["values"]["roc_auc"], perf["roc_auc"]]), ("Recall", [q["values"]["recall"], perf["recall"]]),
                          ("Precision", [q["values"]["precision"], perf["precision"]]), ("Brier score", [q["values"]["brier_score"], perf["brier"]])],
                         [("2017–18 test", "s-navy"), ("2021–23 data", "s-indigo")], row_h=44, label_w=120)
        out.append(card("Degradation check", deg + legend([("2017–18 test set", "s-navy"), ("2021–23 production data", "s-indigo")]),
                        "v2, the champion at the time, unchanged on newer labelled data.",
                        takeaway=f"On newer data ROC-AUC falls from {fmt(q['values']['roc_auc'])} to {fmt(perf['roc_auc'])} and recall from {fmt(q['values']['recall'])} to {fmt(perf['recall'])} — degraded but still above the 0.80 floor."))
    alerts = ""
    sens = {b["batch"]: b for b in (d.get("sensitivity") or {}).get("batches", [])}
    for b in batches:
        scen = sens.get(b["batch"], {}).get("scenarios", {})
        cut = lambda k: (f'<span class="tag {"yes" if scen[k]["retrain_needed"] else "no"}">{"retrain" if scen[k]["retrain_needed"] else "no"}</span>' if k in scen else "—")  # noqa: E731
        alerts += (f'<tr><td><span class="status-chip {WARN if b["retrain_needed"] else PASS}">{SYMBOL[WARN if b["retrain_needed"] else PASS]}</span> '
                   f'{esc(DATASET_NAMES.get(b["batch"], b["batch"]))}</td><td class="num">{b["n"]:,}</td><td class="num">{b["drifted"]}/21</td>'
                   f'<td>{"yes" if b["prediction_drift"] else "no"}</td><td class="num">{fmt(b["roc_auc"])}</td><td class="num">{fmt(b["recall"])}</td>'
                   f'<td>{esc(", ".join(b["reasons"]) or "—")}</td><td>{cut("0.40")}</td><td>{cut("0.50")}</td></tr>')
    if alerts:
        out.append(card("Alerts and retraining decisions", f'<div class="table-wrap"><table><thead><tr><th>Dataset</th><th class="num">Rows</th><th class="num">Drifted</th>'
                                                          f'<th>Prediction drift</th><th class="num">ROC-AUC</th><th class="num">Recall</th><th>Reasons (30% rule)</th>'
                                                          f'<th>At 40%</th><th>At 50%</th></tr></thead><tbody>{alerts}</tbody></table></div>',
                        "Trigger: drift ≥ 30%, recall < 0.777 or ROC-AUC < 0.80. The 40% and 50% columns are the team's sensitivity review."))
    demo = d.get("drift_demo")
    if demo:
        rows = "".join(f'<tr><td>{esc(r["scenario"].replace("_", " ").capitalize())}</td><td class="num">{r["drifted_features"]}/21</td>'
                       f'<td>{"yes" if r["prediction_drift"] else "no"}</td><td><span class="tag {"yes" if r["retrain_needed"] else "no"}">{"retrain" if r["retrain_needed"] else "no"}</span></td>'
                       f'<td>{esc(r["monitored_input"])}</td></tr>' for r in demo)
        out.append(card("Latest induced-drift demo", f'<div class="table-wrap"><table><thead><tr><th>Scenario</th><th class="num">Inputs drifted</th><th>Prediction drift</th>'
                                                     f'<th>Trigger</th><th>Checked on</th></tr></thead><tbody>{rows}</tbody></table></div>', "From python -m scripts.drift_demo."))
    if sets.get("live_loop"):
        out.append(evidently_card(sets["live_loop"]))
    out.append(_grafana_card(d))
    return "".join(out)


def page_experiments(d):
    runs, models, training = d.get("mlflow_runs"), d.get("models") or [], d.get("training")
    out = []
    if runs:
        param_keys = []
        for r in runs:
            for k in r["params"]:
                if k not in param_keys and len(param_keys) < 4 and k not in ("model", "model_name"):
                    param_keys.append(k)
        head = "".join(f"<th>{esc(k.replace('_', ' '))}</th>" for k in param_keys)
        rows = "".join(f'<tr data-search="{esc(r["name"].lower())}"><td><strong>{esc(r["name"])}</strong><br><code>{esc(r["run_id"][:8])}</code></td>'
                       f'<td class="num">{fmt(r["metrics"].get("roc_auc"))}</td><td class="num">{fmt(r["metrics"].get("recall"))}</td>'
                       f'<td class="num">{fmt(r["metrics"].get("train_roc_auc"))}</td><td class="num">{duration(r["seconds"])}</td>'
                       + "".join(f"<td>{esc(str(r['params'].get(k, '—'))[:24])}</td>" for k in param_keys) + "</tr>" for r in runs)
        search = f'<label class="search">{icon("search", 16)}<input type="search" placeholder="Filter runs" data-filter-table="run-table" aria-label="Filter runs"></label>'
        out.append(card("MLflow runs", f'{search}<div class="table-wrap"><table id="run-table"><thead><tr><th>Run</th><th class="num">Test ROC-AUC</th><th class="num">Test recall</th>'
                                        f'<th class="num">Train ROC-AUC</th><th class="num">Duration</th>{head}</tr></thead><tbody>{rows}</tbody></table></div>',
                        "Experiment cardiometabolic-model-comparison on DagsHub (read live). The gap between train and test ROC-AUC shows overfitting."))
        gap = hbar_chart([(r["name"], [r["metrics"].get("train_roc_auc"), r["metrics"].get("roc_auc")]) for r in runs if r["metrics"].get("roc_auc") is not None],
                         [("Train ROC-AUC", "s-grey"), ("Test ROC-AUC", "s-navy")], row_h=40, label_w=170)
        out.append(card("Train vs test ROC-AUC", gap + legend([("Train", "s-grey"), ("Test", "s-navy")]), "Large gaps (trees, XGBoost) mean the model memorised the training data."))
    else:
        out.append(card("MLflow runs", empty_state("Runs not loaded", "Build with --registry to read the MLflow experiment from DagsHub.")))
        if models:
            rows = "".join(f'<tr><td>{esc(m["model"])}</td><td class="num">{fmt(m["roc_auc"])}</td><td class="num">{fmt(m["recall"])}</td></tr>' for m in models)
            out.append(card("Saved comparison", f'<div class="table-wrap"><table><thead><tr><th>Model</th><th class="num">ROC-AUC</th><th class="num">Recall</th></tr></thead><tbody>{rows}</tbody></table></div>',
                            "From reports/model_comparison.csv."))
    if training:
        m = training.get("metrics", {})
        rows = "".join(f'<tr><td>{esc(k)}</td><td class="num">{fmt(val.get("roc_auc"))}</td><td class="num">{fmt(val.get("recall"))}</td>'
                       f'<td class="num">{fmt(val.get("precision"))}</td><td class="num">{fmt(val.get("brier"))}</td></tr>' for k, val in m.items() if isinstance(val, dict))
        facts = (f'<dl class="facts"><div><dt>Trained</dt><dd>{esc(nice_date(training.get("date")))}</dd></div>'
                 f'<div><dt>Training rows</dt><dd>{training.get("training_rows", 0):,} ({training.get("training_rows_2021", 0):,} from 2021–23)</dd></div>'
                 f'<div><dt>Held-out 2021–23 rows</dt><dd>{training.get("test_rows_2021", 0):,}</dd></div><div><dt>Seed</dt><dd>{training.get("seed")}</dd></div>'
                 f'<div><dt>MLflow run</dt><dd><code>{esc(str(training.get("source_run_id", ""))[:8])}</code></dd></div></dl>')
        out.append(card("Retraining run (challenger v3)", facts + f'<div class="table-wrap"><table><thead><tr><th>Holdout</th><th class="num">ROC-AUC</th><th class="num">Recall</th>'
                                                                  f'<th class="num">Precision</th><th class="num">Brier</th></tr></thead><tbody>{rows}</tbody></table></div>',
                        "Triggered by drift; same pipeline settings as the champion."))
    return "".join(out)


def page_registry(d):
    reg, info, promo, comp = d.get("registry"), d.get("model_info"), d.get("promotion"), d.get("comparison")
    out = []
    if reg:
        cards = "".join(f'<div class="version{" champion" if "champion" in r["aliases"] else ""}"><div class="version-top"><strong>v{esc(r["version"])}</strong>'
                        + "".join(f'<span class="alias">{esc(a)}</span>' for a in r["aliases"]) + f'</div><span>run <code>{esc(r["run_id"][:8])}</code></span><span>{esc(r["status"].lower())}</span></div>'
                        for r in reg)
        note = "Read live from the MLflow Model Registry on DagsHub."
    elif info:
        cards = f'<div class="version champion"><div class="version-top"><strong>v{esc(info["model_version"])}</strong><span class="alias">champion</span></div><span>run <code>{esc(str(info.get("source_run_id", ""))[:8])}</code></span></div>'
        if promo and promo.get("registration"):
            r = promo["registration"]
            cards += f'<div class="version"><div class="version-top"><strong>v{esc(str(r["version"]))}</strong><span class="alias">{esc(r["alias"])}</span></div><span>run <code>{esc(str(r["source_run_id"])[:8])}</code></span></div>'
        note = "From saved metadata; build with --registry to read the registry live."
    else:
        return card("Model registry", empty_state("No registry information", "models/model_info.json was not found."))
    out.append(card(f"{MODEL_NAME}", f'<div class="versions">{cards}</div>', note + " The champion alias moves only after a reviewed team decision."))
    if comp:
        rows = ""
        for holdout in ("2017-2018", "2021-2023"):
            ch, cl = comp["champion"].get(holdout, {}), comp["challenger"].get(holdout, {})
            rows += (f'<tr><td>{esc(holdout.replace("-", "–"))}</td><td class="num">{ch.get("n", 0):,}</td><td class="num">{fmt(ch.get("roc_auc"))}</td><td class="num">{fmt(cl.get("roc_auc"))}</td>'
                     f'<td class="num">{fmt(ch.get("recall"))}</td><td class="num">{fmt(cl.get("recall"))}</td><td class="num">{fmt(ch.get("brier"))}</td><td class="num">{fmt(cl.get("brier"))}</td></tr>')
        out.append(card("v2 vs v3 on the same people", f'<div class="table-wrap"><table><thead><tr><th>Holdout</th><th class="num">People</th><th class="num">ROC-AUC v2</th><th class="num">ROC-AUC v3</th>'
                                                        f'<th class="num">Recall v2</th><th class="num">Recall v3</th><th class="num">Brier v2</th><th class="num">Brier v3</th></tr></thead><tbody>{rows}</tbody></table></div>',
                        "Both models on the same held-out people."))
    if promo:
        r = promo.get("rule", {})
        vals = promo.get("values", {})
        checks = [("All hard quality-gate checks pass", vals.get("hard_quality_checks_passed")),
                  ("Recall on 2021–23 does not decrease", (vals.get("challenger_new_recall") or 0) >= (vals.get("champion_new_recall") or 1)),
                  (f"ROC-AUC on 2021–23 ≥ champion − {r.get('new_auc_tolerance', 0.01)}", (vals.get("challenger_new_auc") or 0) >= (vals.get("champion_new_auc") or 1) - r.get("new_auc_tolerance", 0.01)),
                  (f"ROC-AUC on 2017–18 ≥ {r.get('old_auc_floor', 0.8)}", (vals.get("challenger_old_auc") or 0) >= r.get("old_auc_floor", 0.8))]
        items = "".join(f'<li><span class="status-chip {PASS if ok else FAIL}">{SYMBOL[PASS if ok else FAIL]}</span>{esc(text)}</li>' for text, ok in checks)
        first = f'First review, 28 Nov 2026: keep v2 — approved by {d["approval"]}' if d.get("approval") else "First review: keep v2"
        if served_version(d) == "3":
            pending = (d.get("v3_release") or {}).get("pending")
            decision = (f'<div class="decision{" pending" if pending else ""}"><strong>Released: v3 serves since 1 Dec 2026; v2 kept for rollback</strong>'
                        f'<span>{esc(first)}.</span><span>{esc(" ".join(_v3_facts(d.get("v3_release"))))}.</span></div>')
        elif d.get("approval"):
            decision = f'<div class="decision"><strong>Team decision: keep v2 as champion</strong><span>{esc(d["approval"])}</span></div>'
        else:
            decision = '<div class="decision pending"><strong>Release decision pending</strong></div>'
        out.append(card("Promotion review", f'<ul class="checklist">{items}</ul>{decision}',
                        "The rule makes v3 eligible; people decide. v3 loses about 2 points of recall on the original population"
                        + (" and was released on 1 Dec 2026 with v2 kept for rollback." if served_version(d) == "3" else ".")))
    return "".join(out)


def page_cicd(d):
    runs = d.get("ci_runs")
    jobs = ('<ul class="jobs"><li><strong>Offline tests</strong><span>tests that need no data or secrets</span></li>'
            '<li><strong>Data checks and tests</strong><span>required · DVC pull and rebuild, pytest, quality gate, drift + trigger check, this dashboard</span></li>'
            '<li><strong>Docker image builds and starts</strong><span>required · build, smoke test, non-root and read-only checks</span></li>'
            '<li><strong>CD</strong><span>after CI on main · GHCR image per commit, Render deploy, live commit verified</span></li></ul>')
    out = [card("Workflows", jobs, ".github/workflows/ci.yml and cd.yml.")]
    if runs:
        ok = sum(1 for r in runs if r["conclusion"] == "success")
        rows = "".join(f'<tr><td><span class="status-chip {PASS if r["conclusion"] == "success" else (WARN if r["conclusion"] in (None, "cancelled", "skipped") else FAIL)}">'
                       f'{esc((r["conclusion"] or r["status"] or "").replace("_", " "))}</span></td><td><strong>{esc(r["name"])}</strong> #{r["number"]}<br><small>{esc((r["title"] or "")[:70])}</small></td>'
                       f'<td>{esc(r["branch"])}</td><td>{esc(r["event"])}</td><td><code>{esc(r["sha"])}</code></td><td>{esc(nice_date(r["started"]))}</td>'
                       f'<td class="num">{duration(r["seconds"])}</td><td><a href="{esc(r["url"])}" target="_blank" rel="noopener" aria-label="Open run">{icon("external", 15)}</a></td></tr>'
                       for r in runs)
        out.insert(0, '<div class="kpi-grid kpi-4">' + "".join([
            kpi("Recent runs", str(len(runs)), "latest GitHub Actions runs", INFO, kid="ci-k-total"),
            kpi("Succeeded", f"{ok}/{len(runs)}", "of the recent runs", PASS if ok == len(runs) else WARN, kid="ci-k-ok"),
            kpi("Latest run", (runs[0]["conclusion"] or runs[0]["status"] or "").replace("_", " "), f"{runs[0]['name']} on {runs[0]['branch']}",
                PASS if runs[0]["conclusion"] == "success" else WARN, kid="ci-k-latest"),
            kpi("Median duration", duration(sorted(r["seconds"] for r in runs if r["seconds"])[len([r for r in runs if r["seconds"]]) // 2]) if any(r["seconds"] for r in runs) else "—", "per run", INFO),
        ]) + "</div>")
        out.append(card("Execution history", f'<div class="table-wrap"><table><thead><tr><th>Result</th><th>Workflow</th><th>Branch</th><th>Event</th><th>Commit</th><th>Started</th>'
                                              f'<th class="num">Duration</th><th></th></tr></thead><tbody id="ci-rows">{rows}</tbody></table></div>', "From the public GitHub Actions API; refreshed every 2 minutes while this page is open."))
    else:
        out.append(card("Execution history", empty_state("Runs not loaded", "Build with --live to read recent GitHub Actions runs, or open them on GitHub.")
                        + f'<p class="note"><a href="{REPO_URL}/actions" target="_blank" rel="noopener">Open GitHub Actions</a></p>'))
    live = d.get("live")
    if live:
        h, i = live.get("health") or {}, live.get("info") or {}
        body = (f'<dl class="facts"><div><dt>Endpoint</dt><dd><a href="{esc(live["url"])}/docs" target="_blank" rel="noopener">{esc(live["url"])}</a></dd></div>'
                f'<div><dt>Health</dt><dd id="dep-health">{esc(h.get("status", "unreachable"))}</dd></div><div><dt>Model version</dt><dd id="dep-model">{esc(str(h.get("model_version", "—")))}</dd></div>'
                f'<div><dt>Deployed commit</dt><dd><code id="dep-commit">{esc(str(i.get("service_git_commit", "—"))[:7])}</code></dd></div>'
                f'<div><dt>Last checked</dt><dd id="dep-checked">when this page was built</dd></div></dl>')
        out.append(card("Live deployment", body, "Re-checked from your browser every 30 seconds."))
    return "".join(out)


def page_reports(d):
    groups = [("Data", ["reports/validation_2017-2018.json", "reports/validation_2021-2023.json", "dvc.yaml", "docs/data-cleaning-decisions.md"]),
              ("Model", ["reports/model_comparison.csv", "reports/model_quality.json", "models/model_info.json", "docs/model_card.md"]),
              ("Monitoring", ["reports/drift/batch_results.json", "reports/drift/full_production/performance.json", "reports/drift/live_loop/verification.json",
                              "reports/drift/live_loop/drift_summary.json", "reports/drift/live_loop/evidently-live-loop.jpg",
                              "reports/retraining/trigger_sensitivity.json", "docs/monitoring-runbook.md"]),
              ("Governance", ["reports/retraining/comparison.json", "reports/retraining/promotion_decision.json", "reports/retraining/fairness.json",
                              "reports/fairness/champion_2021.json", "reports/fairness/challenger_2021.json", "reports/fairness/aif360_summary.json",
                              "reports/fairness/champion_2017.json", "reports/fairness/challenger_2017.json",
                              "reports/explanations/champion/shap_summary.json", "reports/explanations/challenger/shap_summary.json",
                              "docs/governance.md", "docs/phase3-deliverables.md"])]
    out = []
    for title, paths in groups:
        items = "".join(f'<li><a href="{REPO_URL}/blob/main/{esc(p)}" target="_blank" rel="noopener">{icon("reports", 16)}<span>{esc(p)}</span>{icon("external", 14)}</a></li>' for p in paths)
        out.append(card(title, f'<ul class="filelist">{items}</ul>'))
    views = []
    if d.get("drift_sets", {}).get("live_loop"):
        views.append(("evidently", "Evidently results from the API replay"))
    fairness = d.get("fairlearn", {})
    if any(report and fairness.get((period, "challenger"))
           for (period, model), report in fairness.items() if model == "champion"):
        views.append(("fairlearn", "Fairlearn subgroup comparison"))
    if (d.get("aif360") or {}).get("results"):
        views.append(("aif360", "AIF360 group fairness"))
    if all((d.get("shap") or {}).get(model) for model in ("champion", "challenger")):
        views.append(("shap", "SHAP feature importance"))
    if views:
        items = "".join(f'<li><a href="#{anchor}">{icon("reports", 16)}<span>{label}</span></a></li>'
                        for anchor, label in views)
        out.insert(0, card("Phase 3 report views", f'<ul class="filelist">{items}</ul>'))
    return f'<div class="grid-2">{"".join(out)}</div>'


PLAYGROUND_FIELDS = [  # (name, label, kind, options/range, key field)
    ("age", "Age (years)", "number", (20, 80, 1), True), ("sex", "Sex", "select", [(1, "Male"), (2, "Female")], True),
    ("sbp", "Systolic BP (mmHg)", "number", (60, 260, 1), True), ("dbp", "Diastolic BP (mmHg)", "number", (20, 150, 1), True),
    ("bmi", "BMI (kg/m²)", "number", (12, 80, 0.1), True), ("hdl", "HDL cholesterol (mg/dL)", "number", (10, 200, 1), True),
    ("total_chol", "Total cholesterol (mg/dL)", "number", (50, 600, 1), True),
    ("exercise_min_week", "Exercise (min/week)", "number", (0, 3000, 10), True),
    ("income_ratio", "Income-to-poverty ratio", "number", (0, 5, 0.1), True), ("phq9_score", "PHQ-9 score", "number", (0, 27, 1), True),
    ("smoking_status", "Smoking", "select", [("never", "Never"), ("former", "Former"), ("current", "Current")], True),
    ("told_high_bp", "Told high BP", "select", [(0.0, "No"), (1.0, "Yes")], True),
    ("waist_cm", "Waist (cm)", "number", (30, 200, 1), False), ("pulse", "Pulse (bpm)", "number", (30, 200, 1), False),
    ("height_cm", "Height (cm)", "number", (50, 230, 0.1), False), ("weight_kg", "Weight (kg)", "number", (2, 300, 0.1), False),
    ("education", "Education", "select", [(1.0, "< 9th grade"), (2.0, "9–11th grade"), (3.0, "High school / GED"), (4.0, "Some college"), (5.0, "College graduate")], False),
    ("alcohol_drinks_week", "Alcohol (drinks/week)", "number", (0, 110, 1), False),
    ("sedentary_min_day", "Sedentary (min/day)", "number", (0, 1440, 10), False), ("sleep_hours", "Sleep (hours)", "number", (2, 14, 0.5), False),
    ("phq9_category", "PHQ-9 category", "select", [(v, v.capitalize()) for v in ("minimal", "mild", "moderate", "moderately severe", "severe")], False),
]
PLAYGROUND_PRESETS = {
    "low": {"label": "Low-risk adult", "note": "34-year-old woman, active, healthy weight and blood pressure.",
            "values": dict(age=34, sex=2, education=5.0, income_ratio=4.2, bmi=22.4, waist_cm=78, sbp=112, dbp=70, pulse=64, told_high_bp=0.0,
                           total_chol=172, hdl=68, smoking_status="never", alcohol_drinks_week=2, exercise_min_week=300, sedentary_min_day=360,
                           sleep_hours=7.5, phq9_score=2, phq9_category="minimal")},
    "high": {"label": "High-risk senior", "note": "68-year-old man, obese, treated high blood pressure, low HDL, inactive.",
             "values": dict(age=68, sex=1, education=3.0, income_ratio=1.4, bmi=33.8, waist_cm=118, sbp=152, dbp=88, pulse=78, told_high_bp=1.0,
                            total_chol=228, hdl=36, smoking_status="former", alcohol_drinks_week=6, exercise_min_week=30, sedentary_min_day=600,
                            sleep_hours=6, phq9_score=6, phq9_category="mild")},
    "young": {"label": "Age 20–39 edge case (Issue #25)",
              "note": "29-year-old man with obesity, low HDL, raised blood pressure and smoking. The model still scores him low: age dominates, "
                      "which is why recall for ages 20–39 is 0.12.",
              "values": dict(age=29, sex=1, education=4.0, income_ratio=2.1, bmi=31.5, waist_cm=104, sbp=132, dbp=84, pulse=80, told_high_bp=0.0,
                             total_chol=214, hdl=37, smoking_status="current", alcohol_drinks_week=8, exercise_min_week=60, sedentary_min_day=540,
                             sleep_hours=6, phq9_score=5, phq9_category="mild")},
}


def playground_field(name, label, kind, spec):
    if kind == "select":
        opts = '<option value="">— not given —</option>' if name not in ("sex",) else ""
        opts += "".join(f'<option value="{esc(str(v))}">{esc(t)}</option>' for v, t in spec)
        control = f'<select id="pg-{name}" name="{name}" data-kind="{"text" if isinstance(spec[0][0], str) else "number"}"{" required" if name == "sex" else ""}>{opts}</select>'
    else:
        lo, hi, step = spec
        control = (f'<input id="pg-{name}" name="{name}" type="number" inputmode="decimal" min="{lo}" max="{hi}" step="{step}" '
                   f'placeholder="{lo}–{hi}" data-kind="number"{" required" if name == "age" else ""}>')
    return f'<label class="field" for="pg-{name}"><span>{esc(label)}</span>{control}</label>'


def page_playground(d):
    key = "".join(playground_field(n, lab, k, sp) for n, lab, k, sp, main in PLAYGROUND_FIELDS if main)
    more = "".join(playground_field(n, lab, k, sp) for n, lab, k, sp, main in PLAYGROUND_FIELDS if not main)
    n_more = sum(1 for f in PLAYGROUND_FIELDS if not f[4])
    presets = "".join(f'<button type="button" class="preset" data-preset="{k}"><strong>{esc(p["label"])}</strong>'
                      f'<small>{esc(p["note"].split(".")[0])}</small></button>' for k, p in PLAYGROUND_PRESETS.items())
    sim = d.get("simulator")
    base_opts = "".join(f'<option value="{esc(u)}"></option>' for u in dict.fromkeys([LINKS["api"], LINKS["api_local"]]))
    request = card("Request", f"""<div class="presets" role="group" aria-label="Demo presets">{presets}</div>
<p class="preset-note" id="pg-preset-note">Pick a preset or type a profile. Empty fields are sent as missing and filled by the model's own imputer, as in production.</p>
<form id="pg-form" novalidate>
<label class="field wide" for="pg-base"><span>API base URL</span><input id="pg-base" type="url" value="{esc(LINKS['api'])}" list="pg-bases" spellcheck="false" class="mono"></label>
<datalist id="pg-bases">{base_opts}</datalist>
<div class="fields">{key}</div>
<details class="more"><summary>More inputs ({n_more})</summary><div class="fields">{more}</div></details>
<div class="pg-actions"><button class="btn primary" id="pg-run" type="submit">{icon('play', 16)}<span>Run live prediction</span></button>
<button class="btn" id="pg-clear" type="button">Clear</button></div>
</form>""", "POST /predict with the 21-feature contract (age and sex required).",
                   takeaway="Score any patient profile against the champion model the live API serves.")
    response = card("Response", f"""<div class="pg-status" id="pg-status"><span class="status-chip info">Waiting</span><span>No request sent yet.</span></div>
<div class="gauge"><div class="gauge-top"><span class="gauge-label">Risk probability</span><span class="gauge-value mono" id="pg-pct">—</span></div>
<div class="gauge-track" aria-hidden="true"><span class="gauge-zone low"></span><span class="gauge-zone mod"></span><span class="gauge-zone high"></span>
<span class="gauge-fill" id="pg-fill"></span><span class="gauge-thr" title="Decision threshold 0.50"></span></div>
<div class="gauge-scale mono"><span>0</span><span>30 · Moderate</span><span>50 · threshold</span><span>60 · High</span><span>100</span></div></div>
<dl class="pg-facts">
<div><dt>Risk level (API band)</dt><dd><span class="risk-badge" id="pg-class">—</span></dd></div>
<div><dt>Risk score</dt><dd id="pg-band" class="mono">—</dd></div>
<div><dt>Model decision (threshold 0.50)</dt><dd id="pg-decision" class="mono">—</dd></div>
<div><dt>Model version</dt><dd id="pg-version" class="mono">—</dd></div>
<div><dt>Response latency</dt><dd id="pg-latency" class="mono">—</dd></div></dl>
<p class="note" id="pg-explain">Risk level is the band the API returns: Low below 30, Moderate 30–59, High 60 and above. The model decision is separate: it flags a profile at probability 0.50 or more, the cut used for recall and precision, so a Moderate score of 50–59 is also flagged.</p>
<details class="raw"><summary>Raw JSON request &amp; response</summary>
<div class="raw-grid"><div><div class="raw-label">Request</div><pre class="cmd" id="pg-req">{{}}</pre></div>
<div><div class="raw-label">Response</div><pre class="cmd" id="pg-res">—</pre></div></div></details>
<div class="curl-head"><span class="raw-label">cURL — run the same request from a terminal</span><button class="btn" id="pg-copy" type="button">Copy cURL</button></div>
<pre class="cmd" id="pg-curl">—</pre>""",
                    "Shown exactly as the API returned it." if sim else "Offline fallback unavailable: models/model.skops was not found at build time.",
                    extra_class="pg-out", takeaway="Probability, decision and band from the model version that answered.")
    data = json.dumps({"presets": {k: p["values"] for k, p in PLAYGROUND_PRESETS.items()},
                       "notes": {k: p["note"] for k, p in PLAYGROUND_PRESETS.items()}, "sim": sim}, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    return (f'<div class="pg">{request}{response}</div>'
            f'<script type="application/json" id="pg-data">{data}</script>')


def page_settings(d):
    flags = d.get("flags", {})
    return (card("Appearance", '<div class="seg" role="radiogroup" aria-label="Theme">'
                 '<button type="button" data-theme-set="light">Light</button><button type="button" data-theme-set="dark">Dark</button></div>',
                 "Light is the default; your choice is saved in this browser.")
            + card("Data source", f'<dl class="facts"><div><dt>Built</dt><dd class="mono">{esc(d["generated"])}</dd></div><div><dt>Repository commit</dt><dd><code>{esc(d["commit"])}</code></dd></div>'
                   f'<div><dt>Live API checked</dt><dd>{"yes" if flags.get("live") else "no"}</dd></div><div><dt>MLflow read live</dt><dd>{"yes" if flags.get("registry") else "no"}</dd></div>'
                   f'<div><dt>Mode</dt><dd>{"local server (refresh rebuilds)" if d.get("mode") == "serve" else "static file"}</dd></div></dl>'
                   '<pre class="cmd">python -m scripts.build_pipeline_dashboard --live --registry\npython -m scripts.build_pipeline_dashboard --live --registry --serve   # refresh rebuilds live</pre>',
                   "This page is generated from the evidence files in the repository; nothing is entered by hand.")
            + card("Print or save as PDF", '<button type="button" class="btn" id="print-btn">Print all pages</button>',
                   "Prints every page in order with the navigation hidden."))


# ------------------------------------------------------------------ shell, styles and behaviour
CSS = r"""
:root{--bg:#F7F8FA;--surface:#FFFFFF;--subtle:#F8FAFC;--ink:#0F172A;--ink-2:#334155;--ink-3:#64748B;--line:#E5E7EB;--line-2:#EEF0F3;
--accent:#0F766E;--accent-bg:#E6F4F1;--slate:#475569;--slate2:#94A3B8;--slate3:#CBD5E1;--warn:#B45309;--warn-bg:#FEF3C7;--crit:#BE123C;--crit-bg:#FFE4E6;
--pass:#0F766E;--pass-bg:#E6F4F1;--info:#475569;--info-bg:#F1F5F9;--missing:#94A3B8;--missing-bg:#F1F5F9;--hm:#B45309;--hm-cool:#E2E8F0;--radius:8px}
:root[data-theme="dark"]{--bg:#0B1220;--surface:#111A2B;--subtle:#152036;--ink:#E2E8F0;--ink-2:#CBD5E1;--ink-3:#94A3B8;--line:#22304A;--line-2:#1A263B;
--accent:#2DD4BF;--accent-bg:#0E2E2C;--slate:#94A3B8;--slate2:#64748B;--slate3:#475569;--warn:#F59E0B;--warn-bg:#2D2210;--crit:#FB7185;--crit-bg:#2E1520;
--pass:#2DD4BF;--pass-bg:#0E2E2C;--info:#94A3B8;--info-bg:#1A263B;--missing:#64748B;--missing-bg:#1A263B;--hm:#F59E0B;--hm-cool:#22304A}
*{box-sizing:border-box}html{scroll-padding-top:150px}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 "Plus Jakarta Sans",Inter,"Segoe UI",system-ui,-apple-system,Arial,sans-serif}
a{color:var(--accent)}
.mono,code,pre,.num,.kpi-value,.timeline time,.chart .val,.chart .axis,.step-value,.version-top strong,.facts dd.mono{font-family:"JetBrains Mono",Consolas,ui-monospace,monospace;font-variant-numeric:tabular-nums}
code,pre{font-size:12.5px}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}
.ic{flex:none;display:block}
.app{display:grid;grid-template-columns:240px 1fr;min-height:100vh}
.sidebar{position:sticky;top:0;height:100vh;background:var(--surface);border-right:1px solid var(--line);display:flex;flex-direction:column;padding:16px 12px;overflow-y:auto}
.brand{display:flex;align-items:center;gap:10px;padding:4px 8px 18px}
.brand-mark{width:32px;height:32px;border-radius:8px;background:var(--accent);color:#fff;display:grid;place-items:center}
:root[data-theme="dark"] .brand-mark{color:#0B1220}
.brand strong{display:block;font-size:15px;line-height:1.2;letter-spacing:-.01em}.brand small{color:var(--ink-3);font-size:12px}
.nav-group{margin-bottom:14px}
.nav-label{font-size:11px;font-weight:700;letter-spacing:.08em;color:var(--ink-3);padding:0 10px 6px;text-transform:uppercase}
.nav a{display:flex;align-items:center;gap:10px;padding:7px 10px;border-radius:6px;color:var(--ink-2);text-decoration:none;font-weight:500;font-size:13.5px;border-left:2px solid transparent}
.nav a:hover{background:var(--subtle);color:var(--ink)}
.nav a.active{background:var(--accent-bg);color:var(--accent);border-left-color:var(--accent);border-radius:0 6px 6px 0}
.side-foot{margin-top:auto;padding:12px 10px 4px;color:var(--ink-3);font-size:12px;border-top:1px solid var(--line)}
.side-foot a{color:var(--ink-2)}
.main{min-width:0}
.chrome{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line)}
.topbar{display:flex;align-items:center;gap:14px;padding:12px 32px 10px}
.crumbs{display:flex;align-items:center;gap:8px;min-width:0}.crumbs span{color:var(--ink-3)}.crumbs h1{margin:0;font-size:15px;font-weight:600;white-space:nowrap}
.top-right{margin-left:auto;display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end}
.pill{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);background:var(--surface);border-radius:999px;padding:4px 11px;font-size:12.5px;color:var(--ink-3);white-space:nowrap}
.pill b{font-weight:600;color:var(--ink)}
.dot-status{width:8px;height:8px;border-radius:50%;background:var(--missing);display:inline-block;flex:none}
.dot-status.pass{background:var(--pass)}.dot-status.warn{background:var(--warn)}.dot-status.fail{background:var(--crit)}.dot-status.info{background:var(--slate)}
.dot-status.live{background:var(--pass);animation:livepulse 2s infinite}.live-pill.stale .dot-status.live{background:var(--warn);animation:none}
@keyframes livepulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--pass) 60%,transparent)}70%{box-shadow:0 0 0 7px transparent}100%{box-shadow:0 0 0 0 transparent}}
@media (prefers-reduced-motion:reduce){.dot-status.live{animation:none}}
.live-spark{margin-top:14px}.live-spark svg{display:block;width:100%;height:64px;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
.live-spark small{display:block;margin-top:6px;color:var(--ink-3);font-size:12px}.kpi.flash .kpi-value{animation:kflash 1.2s ease-out}
@keyframes kflash{0%{color:var(--accent)}100%{color:inherit}}
.btn{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:6px;padding:6px 12px;font:inherit;font-size:13px;font-weight:600;cursor:pointer}
.btn:hover{border-color:var(--slate2)}.btn[aria-busy="true"] .ic{animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.btn[aria-busy="true"] .ic{animation:none}html{scroll-behavior:auto}}
html{scroll-behavior:smooth}
.menu-btn{display:none}
.stepper{padding:0 32px 10px}
.steps{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));border:1px solid var(--line);border-radius:var(--radius);background:var(--surface);overflow:hidden}
.step:nth-child(4)::before{content:"→"}
.step{position:relative;display:flex;align-items:center;gap:10px;padding:9px 12px 9px 14px;text-decoration:none;color:var(--ink);border-left:1px solid var(--line-2);min-width:0}
.step:first-child{border-left:0}
.step+.step::before{content:"→";position:absolute;left:-8px;top:50%;transform:translateY(-50%);width:15px;height:15px;border-radius:50%;
background:var(--surface);border:1px solid var(--line);color:var(--ink-3);font-size:10px;line-height:13px;text-align:center;z-index:1}
.step::after{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;background:transparent}
.step.pass::after{background:var(--pass)}.step.warn::after{background:var(--warn)}.step.fail::after{background:var(--crit)}.step.info::after{background:var(--slate3)}
.step:hover{background:var(--subtle)}
.step.current{background:var(--accent-bg)}.step.upstream{background:color-mix(in srgb,var(--accent-bg) 45%,var(--surface))}
.step-num{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:11.5px;font-weight:700;border:1px solid var(--line);color:var(--ink-3);flex:none;font-family:"JetBrains Mono",monospace}
.step.current .step-num,.step.upstream .step-num{background:var(--accent);border-color:var(--accent);color:#fff}
:root[data-theme="dark"] .step.current .step-num,:root[data-theme="dark"] .step.upstream .step-num{color:#0B1220}
.step-text{display:flex;flex-direction:column;min-width:0}
.step-name{font-size:12.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.step-value{font-size:11.5px;color:var(--ink-3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.step-state{margin-left:auto;font-size:12px;font-weight:700;color:var(--ink-3)}
.step.pass .step-state{color:var(--pass)}.step.warn .step-state{color:var(--warn)}.step.fail .step-state{color:var(--crit)}
.step-caption{margin:7px 2px 0;font-size:12.5px;color:var(--ink-3)}
.content{padding:26px 32px 56px;max-width:1300px}
.page{display:none}.page.active{display:block}
.page-head{margin:0 0 20px}.page-head h2{margin:0;font-size:24px;font-weight:700;letter-spacing:-.02em}.page-head p{margin:6px 0 0;color:var(--ink-3);max-width:76ch}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:20px 22px;margin-bottom:18px;min-width:0}
.card-head{margin-bottom:14px}.card-head h3{margin:0;font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3);display:flex;align-items:center;gap:6px}
.card-head .takeaway{margin:6px 0 0;font-size:16px;font-weight:600;line-height:1.4;color:var(--ink);max-width:80ch;letter-spacing:-.005em}
.card-head .sub{margin:4px 0 0;color:var(--ink-3);font-size:12.5px}
.card-head:not(:has(.takeaway)) .sub{font-size:13px}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}.grid-2>.card{margin-bottom:0}
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:18px}
.kpi-grid.kpi-6{grid-template-columns:repeat(6,minmax(0,1fr))}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:14px 16px;min-width:0}
.kpi-label{display:flex;align-items:center;gap:7px;color:var(--ink-3);font-size:12.5px;font-weight:600}
.kpi-value{font-size:23px;font-weight:600;letter-spacing:-.02em;margin-top:6px;line-height:1.15}
.kpi-note{color:var(--ink-3);font-size:12px;margin-top:3px}
.tipicon{color:var(--ink-3);display:inline-flex;cursor:help}
.status-chip{display:inline-flex;align-items:center;gap:5px;border-radius:5px;padding:1px 7px;font-size:12px;font-weight:700;white-space:nowrap}
.status-chip.pass{background:var(--pass-bg);color:var(--pass)}.status-chip.warn{background:var(--warn-bg);color:var(--warn)}.status-chip.fail{background:var(--crit-bg);color:var(--crit)}
.status-chip.info{background:var(--info-bg);color:var(--info)}.status-chip.missing{background:var(--missing-bg);color:var(--missing)}
.phase-chip{font-size:12px;color:var(--ink-3)}
.alert{display:flex;gap:12px;align-items:flex-start;background:var(--warn-bg);border:1px solid color-mix(in srgb,var(--warn) 35%,transparent);color:var(--ink);border-radius:var(--radius);padding:12px 16px;margin-bottom:18px}
.alert-icon{flex:none;width:22px;height:22px;border-radius:50%;background:var(--warn);color:#fff;display:grid;place-items:center;font-weight:800}
.alert strong{color:var(--warn)}.alert a{color:var(--warn);font-weight:600}
.gates{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-bottom:12px}
.gate{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:16px 18px}
.gate-top{display:flex;justify-content:space-between;align-items:center;gap:8px}.gate-label{font-weight:700;font-size:13px}
.gate-value{font-size:34px;font-weight:600;letter-spacing:-.03em;margin:8px 0 2px;color:var(--ink)}
.gate-rule{font-size:12px;color:var(--ink-3)}
.bar-track{position:relative;height:8px;background:var(--line-2);border-radius:99px;margin-top:12px}
.bar-fill{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:99px}
.gate.fail .bar-fill{background:var(--crit)}
.bar-mark{position:absolute;top:-4px;width:2px;height:16px;background:var(--ink);transform:translateX(-1px)}
.secondary{display:flex;flex-wrap:wrap;align-items:center;gap:8px 22px;border:1px solid var(--line);background:var(--surface);border-radius:var(--radius);padding:10px 16px;margin-bottom:18px}
.sec{display:flex;align-items:baseline;gap:8px}.sec-label{display:inline-flex;align-items:center;gap:5px;color:var(--ink-3);font-size:12.5px;font-weight:600}.sec-value{font-size:15px;font-weight:600}
.sec-note{margin-left:auto;color:var(--ink-3);font-size:12px}
.flow{display:grid;grid-template-columns:3fr 4fr 5fr;gap:10px}
.flow-phase{border:1px solid var(--line-2);background:var(--subtle);border-radius:7px;padding:10px 10px 12px}
.flow-phase-label{font-size:12px;color:var(--ink-3);margin-bottom:10px;font-weight:600}
.flow-steps{display:flex;gap:4px;position:relative}
.flow-steps::before{content:"";position:absolute;left:14px;right:14px;top:13px;height:2px;background:var(--line)}
.flow-step{flex:1;display:flex;flex-direction:column;align-items:center;gap:6px;text-decoration:none;color:var(--ink);position:relative;min-width:0}
.flow-dot{width:26px;height:26px;border-radius:50%;display:grid;place-items:center;font-size:12px;font-weight:700;color:#fff;background:var(--missing);box-shadow:0 0 0 3px var(--subtle)}
.flow-step.pass .flow-dot{background:var(--pass)}.flow-step.warn .flow-dot{background:var(--warn)}.flow-step.fail .flow-dot{background:var(--crit)}.flow-step.info .flow-dot{background:var(--slate)}
.flow-name{font-size:12px;font-weight:600;text-align:center;line-height:1.25}.flow-step:hover .flow-name{color:var(--accent)}
.row-link{display:flex;gap:12px;align-items:flex-start;padding:10px 4px;border-top:1px solid var(--line-2);text-decoration:none;color:var(--ink)}
.row-link:first-child{border-top:0}.row-link small{display:block;color:var(--ink-3);font-size:12.5px}.row-link:hover strong{color:var(--accent)}
.timeline{list-style:none;margin:0;padding:0}.timeline li{display:grid;grid-template-columns:190px 1fr;gap:10px;padding:8px 0;border-top:1px solid var(--line-2)}
.timeline li:first-child{border-top:0}.timeline time{color:var(--ink-3);font-size:12px}.timeline a{color:var(--ink);text-decoration:none}.timeline a:hover{color:var(--accent)}
.quick-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.quick{display:flex;align-items:center;gap:9px;padding:10px 12px;border:1px solid var(--line);border-radius:7px;text-decoration:none;color:var(--ink);font-weight:600}
.quick:hover{border-color:var(--accent);color:var(--accent)}
.toolbar{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}
.chip-btn{border:1px solid var(--line);background:var(--surface);color:var(--ink-2);border-radius:999px;padding:4px 11px;font:inherit;font-size:12.5px;font-weight:600;cursor:pointer}
.chip-btn.on{background:var(--ink);border-color:var(--ink);color:var(--surface)}
.stage-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(300px,100%),1fr));gap:12px}
.stage{border:1px solid var(--line);border-radius:7px;padding:14px;background:var(--surface);scroll-margin-top:160px}
.stage.flash{box-shadow:0 0 0 2px var(--accent)}
.stage-top{display:flex;justify-content:space-between;align-items:center}.stage h4{margin:8px 0 2px;font-size:14px}
.stage-headline{margin:0 0 8px;color:var(--accent);font-weight:600}.stage ul{margin:0;padding-left:17px;color:var(--ink-2);font-size:13px}.stage li{margin:2px 0}
.evidence{display:flex;flex-wrap:wrap;gap:5px;margin-top:10px}.evidence a{font-family:"JetBrains Mono",monospace;font-size:11px;color:var(--ink-3);text-decoration:none;border:1px solid var(--line);border-radius:4px;padding:1px 6px;overflow-wrap:anywhere}
.evidence a:hover{color:var(--accent);border-color:var(--accent)}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:700;color:var(--ink-3);font-size:11.5px;letter-spacing:.03em;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap;background:var(--subtle)}
td{padding:8px 10px;border-bottom:1px solid var(--line-2);vertical-align:top}
tbody tr:hover td{background:var(--subtle)}
.num{text-align:right;white-space:nowrap}.mono-cell{font-family:"JetBrains Mono",Consolas,monospace;font-size:12px;color:var(--ink-3)}
tr.champion-row td{background:var(--accent-bg)}tr.champion-row td:first-child{box-shadow:inset 3px 0 0 var(--accent);font-weight:600}
.badge-champ{display:inline-block;margin-left:6px;font-size:11px;font-weight:700;color:var(--accent);border:1px solid var(--accent);border-radius:4px;padding:0 6px}
th[data-sort]{cursor:pointer}th[data-sort]::after{content:" ↕";color:var(--slate2)}th[data-dir="desc"]::after{content:" ↓"}th[data-dir="asc"]::after{content:" ↑"}
.tag{border-radius:4px;padding:1px 6px;font-size:12px;font-weight:700}.tag.yes{background:var(--warn-bg);color:var(--warn)}.tag.no{background:var(--pass-bg);color:var(--pass)}
.search{display:flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin-bottom:10px;max-width:320px;color:var(--ink-3);background:var(--surface)}
.search input{border:0;outline:0;background:transparent;font:inherit;color:var(--ink);width:100%}
.note{color:var(--ink-3);font-size:12.5px;margin:8px 0 0}
.empty{display:flex;flex-direction:column;gap:3px;align-items:flex-start;padding:16px;border:1px dashed var(--line);border-radius:7px;color:var(--ink-3)}
.empty strong{color:var(--ink)}
.chart{width:100%;height:auto;display:block}
.chart .grid{stroke:var(--line-2);stroke-width:1}.chart .axis{fill:var(--ink-3);font-size:11px}.chart .cat{fill:var(--ink);font-size:12.5px;font-family:"Plus Jakarta Sans",sans-serif}.chart .val{fill:var(--ink-2);font-size:11.5px}
.chart .bar:hover{opacity:.8}
.s-navy,.s-teal,.s-pass{fill:var(--accent);stroke:var(--accent)}.s-indigo,.s-slate{fill:var(--slate);stroke:var(--slate)}.s-slate2{fill:var(--slate2);stroke:var(--slate2)}
.s-grey,.s-slate3{fill:var(--slate3);stroke:var(--slate3)}.s-warn{fill:var(--warn);stroke:var(--warn)}.s-crit{fill:var(--crit);stroke:var(--crit)}
.chart .line{fill:none;stroke-width:2.2}.chart .pt{stroke:var(--surface);stroke-width:2}
.chart .limit{stroke:var(--crit);stroke-dasharray:4 4;stroke-width:1.3}.chart .limit-label{fill:var(--crit);font-size:11.5px;font-weight:700}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin-top:8px;font-size:12.5px;color:var(--ink-3)}.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:10px;height:10px;border-radius:2px;display:inline-block}.sw.s-navy,.sw.s-teal{background:var(--accent)}.sw.s-indigo,.sw.s-slate{background:var(--slate)}.sw.s-slate2{background:var(--slate2)}
.sw.s-grey,.sw.s-slate3{background:var(--slate3)}.sw.s-warn{background:var(--warn)}.sw.s-crit{background:var(--crit)}.sw.s-cool{background:var(--hm-cool)}.sw.s-hot{background:var(--hm)}
.donut-track{fill:none;stroke:var(--line-2);stroke-width:20}.donut-seg{fill:none;stroke-width:20}.donut-seg.s-slate{stroke:var(--slate3)}.donut-seg.s-crit{stroke:var(--crit)}
.donut-seg.s-navy{stroke:var(--accent)}.donut-seg.s-indigo{stroke:var(--slate)}
.donut-value{font-size:22px;font-weight:600;fill:var(--ink);font-family:"JetBrains Mono",monospace}.donut-label{font-size:12px;fill:var(--ink-3)}.center{display:flex;flex-direction:column;align-items:center}
.heatmap th{background:transparent;font-weight:600;color:var(--ink-3);letter-spacing:0}.heatmap th[scope="row"]{white-space:nowrap}
.heatmap thead th{font-size:11.5px;text-align:center;white-space:normal;min-width:72px}
.hm-cell{text-align:center;font-size:12px;border:2px solid var(--surface);background:color-mix(in srgb,var(--hm-cool) calc((1 - var(--lvl)) * 100%),color-mix(in srgb,var(--hm) 45%,var(--hm-cool)));color:var(--ink);font-family:"JetBrains Mono",monospace}
.hm-cell.hm-hot{background:color-mix(in srgb,var(--hm) calc(30% + var(--lvl) * 60%),var(--surface));font-weight:700}
.hm-na{color:var(--ink-3);text-align:center}
.cm{display:grid;grid-template-columns:150px 1fr 1fr;gap:6px;max-width:560px}
.cm-h{font-size:12px;color:var(--ink-3);display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;font-weight:600}.cm-h.side{align-items:flex-start;text-align:left}
.cm-c{border-radius:7px;padding:14px 10px;text-align:center;display:flex;flex-direction:column;gap:2px}
.cm-c b{font-size:26px;font-weight:600}.cm-c span{font-size:12.5px;font-weight:700}.cm-c small{font-size:11.5px;color:var(--ink-3)}
.cm-c.good{background:var(--accent);color:#fff}.cm-c.good small{color:rgba(255,255,255,.8)}
:root[data-theme="dark"] .cm-c.good{color:#0B1220}:root[data-theme="dark"] .cm-c.good small{color:#0B1220}
.cm-c.neutral{background:var(--info-bg);color:var(--slate)}.cm-c.crit{background:var(--crit-bg);color:var(--crit)}.cm-c.warnc{background:var(--warn-bg);color:var(--warn)}
figure{margin:0}figure img{width:100%;border-radius:6px;border:1px solid var(--line);display:block;background:#fff}
.facts{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px 18px;margin:0 0 12px}.facts dt{color:var(--ink-3);font-size:12px}.facts dd{margin:2px 0 0;font-weight:600;overflow-wrap:anywhere}
.versions{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px}
.version{border:1px solid var(--line);border-radius:7px;padding:12px 14px;display:flex;flex-direction:column;gap:3px;color:var(--ink-3);font-size:12.5px}
.version.champion{border-color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
.version-top{display:flex;align-items:center;gap:8px}.version-top strong{font-size:20px;color:var(--ink)}
.alias{font-size:11.5px;font-weight:700;color:var(--accent);background:var(--accent-bg);border-radius:4px;padding:1px 6px}
.checklist{list-style:none;padding:0;margin:0 0 12px}.checklist li{display:flex;gap:10px;align-items:center;padding:6px 0;border-top:1px solid var(--line-2)}.checklist li:first-child{border-top:0}
.decision{border-left:3px solid var(--accent);background:var(--subtle);padding:10px 14px;border-radius:0 6px 6px 0}.decision strong{display:block}.decision span{color:var(--ink-3);font-size:12.5px}
.decision.pending{border-left-color:var(--warn)}
.jobs{list-style:none;padding:0;margin:0}.jobs li{display:grid;grid-template-columns:240px 1fr;gap:10px;padding:8px 0;border-top:1px solid var(--line-2)}.jobs li:first-child{border-top:0}.jobs span{color:var(--ink-3)}
.filelist{list-style:none;padding:0;margin:0}.filelist a{display:flex;gap:9px;align-items:center;padding:7px 4px;border-top:1px solid var(--line-2);text-decoration:none;color:var(--ink)}
.filelist li:first-child a{border-top:0}.filelist a span{flex:1;overflow-wrap:anywhere;font-family:"JetBrains Mono",monospace;font-size:12.5px}.filelist a:hover{color:var(--accent)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;margin-bottom:12px}.seg button{border:0;background:var(--surface);color:var(--ink-2);padding:6px 14px;font:inherit;font-weight:600;font-size:12.5px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}.seg button.on{background:var(--ink);color:var(--surface)}
.cmd{background:var(--subtle);border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin:0;white-space:pre-wrap;overflow-wrap:anywhere}
#tooltip{position:fixed;z-index:50;pointer-events:none;background:#0F172A;color:#fff;font-size:12px;padding:5px 8px;border-radius:5px;max-width:300px;opacity:0;transition:opacity .1s}
#tooltip.show{opacity:1}
.toast{position:fixed;right:20px;bottom:20px;z-index:40;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px 14px;max-width:380px;box-shadow:0 8px 24px rgba(15,23,42,.12);display:none}
.toast.show{display:block}.toast pre{margin:8px 0 0}
.page-foot{color:var(--ink-3);font-size:12px;margin-top:28px;border-top:1px solid var(--line);padding-top:14px}
.backdrop{display:none}
.topbar{flex-wrap:nowrap}.top-right{flex-wrap:nowrap;gap:6px}.top-right .pill{padding:3px 9px}.top-right .btn{padding:5px 10px;white-space:nowrap}
.kpi-label{flex-wrap:nowrap;white-space:nowrap;min-width:0}.kpi-label>span:not(.dot-status):not(.tipicon){overflow:hidden;text-overflow:ellipsis}.kpi-label .tipicon{margin-left:auto}
.page-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
.head-actions,.card-actions{display:flex;gap:8px;flex-wrap:wrap}.card-actions{margin-bottom:12px}.aif-table td.aif-out{background:color-mix(in srgb,var(--warn) 16%,transparent);font-weight:600}.aif-table th small{color:var(--ink-3);font-weight:400}.grafana-facts{list-style:none;margin:0 0 14px;padding:0;display:grid;gap:8px}.grafana-facts li{display:grid;grid-template-columns:90px 1fr;gap:10px;font-size:13.5px}.grafana-facts strong{color:var(--ink-3);font-weight:600}.grafana-local{margin-top:14px}.grafana-local summary{cursor:pointer;color:var(--ink-3);font-size:13px;margin-bottom:10px}.card-actions:last-child{margin-bottom:0}.link-btn{text-decoration:none}.link-btn:hover{border-color:var(--accent);color:var(--accent)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}.btn.primary:hover{filter:brightness(1.08)}
:root[data-theme="dark"] .btn.primary{color:#0B1220}
.stack-label{padding:12px 0 6px}.stack{display:grid;gap:2px;margin:0 -6px}
.stack-link{display:flex;align-items:center;gap:8px;padding:5px 6px;border-radius:6px;text-decoration:none;color:var(--ink-2)}
.stack-link:hover{background:var(--subtle);color:var(--accent)}.stack-link span{flex:1;min-width:0;line-height:1.2}
.stack-link strong{display:block;font-size:12.5px;font-weight:600}.stack-link small{font-size:11px;color:var(--ink-3)}.stack-link>.ic:last-child{color:var(--ink-3)}
.pg{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:18px;align-items:start}.pg>.card{margin-bottom:0}
.pg-out{position:sticky;top:150px}
.presets{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.preset{display:flex;flex-direction:column;gap:2px;text-align:left;border:1px solid var(--line);background:var(--surface);border-radius:7px;padding:9px 11px;font:inherit;color:var(--ink);cursor:pointer}
.preset strong{font-size:13px}.preset small{color:var(--ink-3);font-size:11.5px;line-height:1.35}
.preset:hover{border-color:var(--slate2)}.preset.on{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);background:var(--accent-bg)}
.preset[data-preset="young"].on{border-color:var(--warn);box-shadow:inset 0 0 0 1px var(--warn);background:var(--warn-bg)}
.preset-note{margin:10px 0 14px;font-size:12.5px;color:var(--ink-3)}
.fields{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 12px}
.field{display:flex;flex-direction:column;gap:4px;min-width:0}.field span{font-size:12px;font-weight:600;color:var(--ink-2)}
.field.wide{margin-bottom:14px}
.field input,.field select{font:inherit;font-size:13px;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 9px;min-width:0;width:100%}
.field input{font-family:"JetBrains Mono",monospace;font-variant-numeric:tabular-nums}
.field input:focus,.field select:focus{outline:2px solid color-mix(in srgb,var(--accent) 35%,transparent);border-color:var(--accent)}
.field input:invalid:not(:placeholder-shown){border-color:var(--crit)}
.more{margin-top:12px;border-top:1px solid var(--line-2);padding-top:10px}.more summary{cursor:pointer;font-weight:600;font-size:13px;color:var(--ink-2);margin-bottom:10px}
.pg-actions{display:flex;gap:8px;margin-top:16px}
.pg-status{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:13px;color:var(--ink-2);margin-bottom:16px;min-height:24px}
.gauge-top{display:flex;justify-content:space-between;align-items:baseline}.gauge-label{font-size:12px;font-weight:700;color:var(--ink-3);text-transform:uppercase;letter-spacing:.06em}
.gauge-value{font-size:44px;font-weight:600;letter-spacing:-.03em;line-height:1.1}
.gauge-track{position:relative;height:14px;border-radius:99px;overflow:hidden;display:flex;margin-top:8px;background:var(--line-2)}
.gauge-zone{height:100%;opacity:.35}.gauge-zone.low{width:30%;background:var(--slate3)}.gauge-zone.mod{width:30%;background:var(--warn-bg)}.gauge-zone.high{width:40%;background:var(--crit-bg)}
.gauge-fill{position:absolute;left:0;top:0;bottom:0;width:0;background:var(--accent);border-radius:99px;transition:width .5s ease}
.gauge-fill.high{background:var(--crit)}.gauge-fill.mod{background:var(--warn)}
.gauge-thr{position:absolute;left:50%;top:-2px;bottom:-2px;width:2px;background:var(--ink)}
.gauge-scale{position:relative;height:16px;font-size:10.5px;color:var(--ink-3);margin-top:4px}
.gauge-scale span{position:absolute;transform:translateX(-50%);white-space:nowrap}.gauge-scale span:nth-child(1){left:0;transform:none}
.gauge-scale span:nth-child(2){left:30%}.gauge-scale span:nth-child(3){left:50%;top:0;display:none}.gauge-scale span:nth-child(4){left:60%}.gauge-scale span:nth-child(5){right:0;left:auto;transform:none}
.pg-facts{display:grid;grid-template-columns:1fr 1fr;gap:12px 18px;margin:18px 0 6px}.pg-facts dt{font-size:12px;color:var(--ink-3)}.pg-facts dd{margin:3px 0 0;font-size:16px;font-weight:600}
.risk-badge{display:inline-block;border-radius:5px;padding:2px 9px;font-size:13.5px;font-weight:700;background:var(--info-bg);color:var(--slate)}
.risk-badge.high{background:var(--crit-bg);color:var(--crit)}.risk-badge.low{background:var(--pass-bg);color:var(--pass)}.risk-badge.mod{background:var(--warn-bg);color:var(--warn)}
.raw{margin:14px 0 10px;border-top:1px solid var(--line-2);padding-top:10px}.raw summary{cursor:pointer;font-weight:600;font-size:13px;color:var(--ink-2)}
.raw-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}.raw-label{font-size:11.5px;font-weight:700;color:var(--ink-3);text-transform:uppercase;letter-spacing:.05em;display:block;margin-bottom:4px}
.raw pre{max-height:260px;overflow:auto;font-size:11.5px}
.curl-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px}.curl-head .raw-label{margin:0}
#pg-curl{font-size:11.5px;max-height:160px;overflow:auto}
@media (max-width:1240px){.kpi-grid.kpi-6{grid-template-columns:repeat(3,minmax(0,1fr))}.quick-grid{grid-template-columns:repeat(2,1fr)}.steps{grid-template-columns:repeat(3,minmax(0,1fr))}
.step:nth-child(4){border-left:0}.step:nth-child(n+4){border-top:1px solid var(--line-2)}.step:nth-child(4)::before{display:none}}
@media (max-width:1024px){.app{grid-template-columns:1fr}.sidebar{position:fixed;left:0;top:0;bottom:0;width:252px;z-index:30;transform:translateX(-100%);transition:transform .2s}
.app.nav-open .sidebar{transform:none}.app.nav-open .backdrop{display:block;position:fixed;inset:0;background:rgba(15,23,42,.35);z-index:20}
.menu-btn{display:inline-flex}.grid-2{grid-template-columns:1fr}.pg{grid-template-columns:1fr}.pg-out{position:static}.kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.flow{grid-template-columns:1fr}.gates{grid-template-columns:1fr}
.chrome{position:static}html{scroll-padding-top:16px}}
@media (max-width:640px){.content{padding:18px 16px 40px}.topbar{padding:10px 16px}.stepper{padding:0 16px 10px}.steps{grid-template-columns:repeat(2,minmax(0,1fr))}
.step:nth-child(odd){border-left:0}.step:nth-child(4){border-left:1px solid var(--line-2)}.step:nth-child(n+3){border-top:1px solid var(--line-2)}
.top-right .pill{display:none}.top-right{flex-wrap:nowrap}.crumbs>span{display:none}.crumbs h1{overflow:hidden;text-overflow:ellipsis}.kpi-grid,.kpi-grid.kpi-6{grid-template-columns:1fr 1fr}.timeline li{grid-template-columns:1fr}.jobs li{grid-template-columns:1fr}.cm{grid-template-columns:100px 1fr 1fr}.sec-note{margin-left:0}.fields{grid-template-columns:1fr 1fr}.presets{grid-template-columns:1fr}.raw-grid{grid-template-columns:1fr}
.step+.step::before{display:none}#refresh span{display:none}}
@media print{@page{margin:14mm}body{background:#fff;font-size:12px}.sidebar,.chrome,#tooltip,.toast,.menu-btn,.view-toggle,.toolbar,.search,#print-btn,.head-actions,#page-playground{display:none!important}
.app{display:block}.content{padding:0;max-width:none}.page{display:block!important;break-before:page}.page:first-of-type{break-before:auto}
.card,.gate,.kpi,.stage,.alert{break-inside:avoid;box-shadow:none}.view[hidden]{display:block!important}a{color:inherit;text-decoration:none}}
"""

JS = r"""
(function(){
  var root=document.documentElement, app=document.querySelector('.app');
  function getTheme(){try{return localStorage.getItem('ms-theme')||'light';}catch(e){return 'light';}}
  function applyTheme(t){if(t!=='dark'){t='light';} root.dataset.theme=t; try{localStorage.setItem('ms-theme',t);}catch(e){}
    document.querySelectorAll('[data-theme-set]').forEach(function(b){b.classList.toggle('on',b.dataset.themeSet===t);});
    var tg=document.getElementById('theme-toggle'); if(tg){tg.setAttribute('aria-pressed',t==='dark'); tg.querySelector('span').textContent=t==='dark'?'Light':'Dark';}}
  applyTheme(getTheme());
  document.querySelectorAll('[data-theme-set]').forEach(function(b){b.addEventListener('click',function(){applyTheme(b.dataset.themeSet);});});
  var tg=document.getElementById('theme-toggle'); tg.addEventListener('click',function(){applyTheme(root.dataset.theme==='dark'?'light':'dark');});

  var pages=[].slice.call(document.querySelectorAll('.page')), links=[].slice.call(document.querySelectorAll('.nav a[data-page]'));
  var steps=[].slice.call(document.querySelectorAll('.step')), caption=document.getElementById('step-caption');
  var titles={}; links.forEach(function(a){titles[a.dataset.page]=a.textContent.trim();});
  function markSteps(page){
    var current=-1; steps.forEach(function(s,i){if(s.dataset.pageLink===page&&current<0){current=i;}});
    steps.forEach(function(s,i){s.classList.toggle('current',i===current); s.classList.toggle('upstream',current>=0&&i<current);
      if(i===current){s.setAttribute('aria-current','step');}else{s.removeAttribute('aria-current');}});
    caption.textContent=current>=0?steps[current].dataset.caption:'Six lifecycle steps; select one to open it. Data flows left to right into the live model.';
  }
  function show(hash){
    var id=(hash||'').replace('#','')||'overview', target=document.getElementById(id), page=id;
    if(!document.getElementById('page-'+id)){ var host=target&&target.closest('.page'); page=host?host.id.replace('page-',''):'overview'; }
    pages.forEach(function(p){p.classList.toggle('active',p.id==='page-'+page);});
    links.forEach(function(a){var on=a.dataset.page===page; a.classList.toggle('active',on); if(on){a.setAttribute('aria-current','page');}else{a.removeAttribute('aria-current');}});
    document.getElementById('page-title').textContent=titles[page]||'Overview';
    document.title=(titles[page]||'Overview')+' · MediSentinel MLOps';
    markSteps(page); app.classList.remove('nav-open');
    if(target&&!document.getElementById('page-'+id)){ requestAnimationFrame(function(){target.scrollIntoView({block:'start',behavior:'smooth'}); target.classList.add('flash'); setTimeout(function(){target.classList.remove('flash');},1600);}); }
    else { window.scrollTo({top:0}); }
  }
  window.addEventListener('hashchange',function(){show(location.hash);}); show(location.hash);
  steps.forEach(function(s){s.addEventListener('mouseenter',function(){caption.textContent=s.dataset.caption;});
    s.addEventListener('mouseleave',function(){markSteps(document.querySelector('.page.active').id.replace('page-',''));});});
  document.getElementById('menu').addEventListener('click',function(){app.classList.toggle('nav-open');});
  document.querySelector('.backdrop').addEventListener('click',function(){app.classList.remove('nav-open');});

  document.querySelectorAll('[data-filter]').forEach(function(btn){btn.addEventListener('click',function(){
    document.querySelectorAll('[data-filter]').forEach(function(b){b.classList.toggle('on',b===btn);});
    document.querySelectorAll('.stage').forEach(function(s){s.style.display=(btn.dataset.filter==='all'||s.dataset.status===btn.dataset.filter)?'':'none';});});});
  document.querySelectorAll('[data-filter-table]').forEach(function(input){input.addEventListener('input',function(){
    var q=input.value.trim().toLowerCase(); document.querySelectorAll('#'+input.dataset.filterTable+' tbody tr').forEach(function(tr){
      tr.style.display=!q||(tr.dataset.search||tr.textContent.toLowerCase()).indexOf(q)>-1?'':'none';});});});
  document.querySelectorAll('table.sortable th[data-sort]').forEach(function(th){th.addEventListener('click',function(){
    var table=th.closest('table'), idx=[].indexOf.call(th.parentNode.children,th), body=table.tBodies[0];
    var dir=th.dataset.dir==='desc'?'asc':'desc'; table.querySelectorAll('th').forEach(function(h){delete h.dataset.dir;}); th.dataset.dir=dir;
    [].slice.call(body.rows).sort(function(a,b){var x=parseFloat(a.cells[idx].dataset.v),y=parseFloat(b.cells[idx].dataset.v);return dir==='desc'?y-x:x-y;}).forEach(function(r){body.appendChild(r);});});});
  document.querySelectorAll('.view-toggle').forEach(function(group){var host=group.parentNode;
    group.querySelectorAll('[data-view]').forEach(function(btn){btn.addEventListener('click',function(){
      group.querySelectorAll('[data-view]').forEach(function(b){var on=b===btn; b.classList.toggle('on',on); b.setAttribute('aria-selected',on);});
      host.querySelectorAll('[data-view-panel]').forEach(function(p){p.hidden=p.dataset.viewPanel!==btn.dataset.view;});});});});

  var tip=document.getElementById('tooltip');
  function move(e){tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px'; tip.style.top=(e.clientY+16)+'px';}
  document.addEventListener('mouseover',function(e){var t=e.target.closest('[data-tip]'); if(!t){tip.classList.remove('show');return;} tip.textContent=t.dataset.tip; tip.classList.add('show'); move(e);});
  document.addEventListener('mousemove',function(e){if(tip.classList.contains('show')){move(e);}});
  document.addEventListener('focusin',function(e){var t=e.target.closest('[data-tip]'); if(!t){return;} var r=t.getBoundingClientRect(); tip.textContent=t.dataset.tip; tip.classList.add('show'); tip.style.left=r.left+'px'; tip.style.top=(r.bottom+6)+'px';});
  document.addEventListener('focusout',function(){tip.classList.remove('show');});

  var built=new Date(document.body.dataset.built);
  function ago(){var m=Math.round((Date.now()-built)/60000); var el=document.getElementById('ago'); if(!el||isNaN(m)){return;}
    el.textContent=m<1?'just now':m<60?m+' min ago':m<1440?Math.round(m/60)+' h ago':Math.round(m/1440)+' d ago';}
  ago(); setInterval(ago,60000);

  var refresh=document.getElementById('refresh'), toast=document.getElementById('toast');
  refresh.addEventListener('click',function(){
    if(document.body.dataset.mode==='serve'){refresh.setAttribute('aria-busy','true'); refresh.disabled=true;
      fetch('/rebuild',{method:'POST'}).then(function(r){if(!r.ok){throw new Error('HTTP '+r.status);} location.reload();})
        .catch(function(err){refresh.removeAttribute('aria-busy'); refresh.disabled=false; toast.querySelector('p').textContent='Refresh failed: '+err.message+'. Is the dashboard server still running?'; toast.classList.add('show');});
    } else { toast.classList.add('show'); }
  });
  document.getElementById('toast-close').addEventListener('click',function(){toast.classList.remove('show');});
  document.getElementById('copy-cmd').addEventListener('click',function(){var t=toast.querySelector('pre').textContent;
    (navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(function(){document.getElementById('copy-cmd').textContent='Copied';}).catch(function(){});});
  (function playground(){
    var form=document.getElementById('pg-form'); if(!form){return;}
    var data=JSON.parse(document.getElementById('pg-data').textContent), sim=data.sim;
    var base=document.getElementById('pg-base'), run=document.getElementById('pg-run'), note=document.getElementById('pg-preset-note');
    var $=function(id){return document.getElementById(id);}, defaultNote=note.textContent, last=null;
    try{var saved=localStorage.getItem('ms-api-base'); if(saved){base.value=saved;}}catch(e){}
    function payload(){var p={}; form.querySelectorAll('[name]').forEach(function(el){if(el.value===''){return;}
      p[el.name]=el.dataset.kind==='number'?Number(el.value):el.value;}); return p;}
    function fill(values){form.querySelectorAll('[name]').forEach(function(el){var v=values[el.name]; el.value=(v===undefined||v===null)?'':String(v);
      if(el.tagName==='SELECT'&&v!=null&&el.value===''){[].forEach.call(el.options,function(o){if(o.value!==''&&Number(o.value)===Number(v)){el.value=o.value;}});}});
      if(values.education!=null||values.waist_cm!=null){form.querySelector('details.more').open=false;}}
    function curl(p){return "curl -X POST '"+endpoint()+"' \\\n  -H 'Content-Type: application/json' \\\n  -d '"+JSON.stringify(p)+"'";}
    function endpoint(){return base.value.trim().replace(/\/+$/,'')+'/predict';}
    function refreshPreview(){var p=payload(); $('pg-req').textContent=JSON.stringify(p,null,2); $('pg-curl').textContent=curl(p);}
    document.querySelectorAll('[data-preset]').forEach(function(b){b.addEventListener('click',function(){
      document.querySelectorAll('[data-preset]').forEach(function(x){x.classList.toggle('on',x===b);});
      form.reset(); fill(data.presets[b.dataset.preset]); note.textContent=data.notes[b.dataset.preset]; refreshPreview();});});
    form.addEventListener('input',function(){document.querySelectorAll('[data-preset]').forEach(function(x){x.classList.remove('on');}); note.textContent=defaultNote; refreshPreview();});
    base.addEventListener('change',function(){try{localStorage.setItem('ms-api-base',base.value.trim());}catch(e){} refreshPreview();});
    $('pg-clear').addEventListener('click',function(){form.reset(); try{base.value=localStorage.getItem('ms-api-base')||base.defaultValue;}catch(e){base.value=base.defaultValue;}
      document.querySelectorAll('[data-preset]').forEach(function(x){x.classList.remove('on');}); note.textContent=defaultNote; refreshPreview();});
    function simulate(p){var z=sim.intercept,k=0;
      sim.numeric.forEach(function(f){var v=p[f.name]; if(v==null){v=f.median;} z+=sim.coef[k++]*((v-f.mean)/f.scale);});
      sim.categorical.forEach(function(f){var v=p[f.name]; if(v==null){v=f.fill;} f.categories.forEach(function(c){z+=sim.coef[k++]*(String(c)===String(v)||Number(c)===Number(v)?1:0);});});
      var prob=1/(1+Math.exp(-z)), score=Math.round(prob*1000)/10;
      return {probability:Math.round(prob*10000)/10000,risk_score:score,risk_band:score>=60?'High':score>=30?'Moderate':'Low',model_version:String(sim.version),
        disclaimer:'Simulated in the browser from the champion v'+sim.version+' coefficients exported at build time; not a live API response.'};}
    function status(kind,label,text){$('pg-status').innerHTML='<span class="status-chip '+kind+'"></span><span></span>';
      $('pg-status').firstChild.textContent=label; $('pg-status').lastChild.textContent=text;}
    function show(res,ms,mode){var prob=res.probability, thr=sim?sim.threshold:0.5, high=prob>=thr;
      $('pg-pct').textContent=(prob*100).toFixed(1)+'%'; $('pg-fill').style.width=Math.max(1,prob*100)+'%'; var band=String(res.risk_band||''), level=band==='High'?'high':band==='Moderate'?'mod':'low';
      $('pg-fill').classList.toggle('high',level==='high'); $('pg-fill').classList.toggle('mod',level==='mod');
      var c=$('pg-class'); c.textContent=(band||'—')+' risk'; c.className='risk-badge '+level;
      $('pg-band').textContent=res.risk_score+' / 100'; $('pg-decision').textContent=high?'Flagged (≥ 0.50)':'Not flagged (< 0.50)'; $('pg-version').textContent='v'+res.model_version;
      $('pg-latency').textContent=mode==='sim'?'— simulated':Math.round(ms)+' ms'; $('pg-res').textContent=JSON.stringify(res,null,2);}
    function fallback(reason){var p=last;
      if(!sim){status('fail','API unreachable',reason+' — no offline model was exported. Run the cURL command below in a terminal.'); $('pg-res').textContent=reason; return;}
      status('warn','API unreachable — showing simulated v'+sim.version+' response',reason+'. Run the cURL below to call the API from a terminal.'); show(simulate(p),0,'sim');}
    form.addEventListener('submit',function(e){e.preventDefault();
      if(!form.reportValidity()){return;}
      var p=payload(); last=p; refreshPreview(); var url=base.value.trim().replace(/\/+$/,'');
      if(!/^https?:\/\//.test(url)){status('fail','Invalid URL','Enter an API base URL starting with http:// or https://.'); return;}
      run.disabled=true; run.setAttribute('aria-busy','true'); status('info','Sending','POST '+url+'/predict …');
      ['pg-pct','pg-band','pg-version','pg-latency','pg-class','pg-decision'].forEach(function(id){$(id).textContent='…';}); $('pg-class').className='risk-badge';
      $('pg-fill').style.width='0'; $('pg-res').textContent='—';
      var slow=setTimeout(function(){status('info','Waiting','The hosted API sleeps when idle; the first request can take up to a minute.');},4000);
      var ctrl=window.AbortController?new AbortController():null, timer=setTimeout(function(){if(ctrl){ctrl.abort();}},70000), t0=performance.now();
      var viaProxy=document.body.dataset.mode==='serve', target=viaProxy?'/proxy/predict?base='+encodeURIComponent(url):url+'/predict';
      fetch(target,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p),signal:ctrl?ctrl.signal:undefined})
        .then(function(r){var ms=performance.now()-t0; return r.json().catch(function(){return {};}).then(function(body){
          if(r.ok){status('pass','Live response','HTTP '+r.status+' from '+url+(viaProxy?' (via the local dashboard server)':'')+'.'); show(body,ms,'live'); return;}
          if(body&&body.proxy_error){fallback(body.proxy_error); return;}
          status('fail','HTTP '+r.status,(body&&body.detail&&body.detail[0]&&body.detail[0].msg)?body.detail[0].loc.slice(-1)[0]+': '+body.detail[0].msg:'The API rejected the request.');
          $('pg-res').textContent=JSON.stringify(body,null,2);});})
        .catch(function(err){fallback(err&&err.name==='AbortError'?'No answer within 70 s':'Request blocked or offline ('+(err&&err.message||'network error')+')');})
        .then(function(){clearTimeout(slow); clearTimeout(timer); run.disabled=false; run.removeAttribute('aria-busy');});});
    $('pg-copy').addEventListener('click',function(){var b=this; (navigator.clipboard?navigator.clipboard.writeText($('pg-curl').textContent):Promise.reject())
      .then(function(){b.textContent='Copied'; setTimeout(function(){b.textContent='Copy cURL';},1500);}).catch(function(){});});
    refreshPreview();
  })();
  var pb=document.getElementById('print-btn'); if(pb){pb.addEventListener('click',function(){window.print();});}

  /* Live layer: keeps the published page current without a rebuild.
     /health and /model-info come from the live API (its CORS allows the Pages origin);
     CI runs from the public GitHub Actions API (60 requests/hour per visitor, so every 2 min). */
  var live=(function(){
    var api=(document.body.dataset.api||'').replace(/\/+$/,'');
    var local=location.protocol==='file:'||/^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
    var pill=document.getElementById('live-pill'), agoEl=document.getElementById('live-ago');
    var RUNS='https://api.github.com/repos/Rishi799/health-wellness-mlops/actions/runs?per_page=12';
    var lastOk=0, lat=[], timers=[], busy=false;
    function $(id){return document.getElementById(id);}
    function e(t){return String(t==null?'':t).replace(/[&<>"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];});}
    function setText(id,t){var el=$(id); if(el){el.textContent=t;}}
    function setKpi(id,value,note,status){var k=$(id); if(!k){return;}
      var v=k.querySelector('.kpi-value'), n=k.querySelector('.kpi-note'), dot=k.querySelector('.dot-status');
      if(v&&v.textContent!==value){v.textContent=value; k.classList.remove('flash'); void k.offsetWidth; k.classList.add('flash');}
      if(n&&note!=null){n.textContent=note;} if(dot&&status){dot.className='dot-status '+status;}}
    function timed(url,ms){var ctrl=window.AbortController?new AbortController():null, t=ctrl?setTimeout(function(){ctrl.abort();},ms):0, t0=performance.now();
      return fetch(url,{cache:'no-store',signal:ctrl?ctrl.signal:undefined}).then(function(r){clearTimeout(t); if(!r.ok){throw new Error('HTTP '+r.status);}
        return r.json().then(function(j){return {json:j,ms:performance.now()-t0};});});}
    function spark(){var svg=$('lv-spark'); if(!svg||lat.length<2){return;}
      var max=Math.max.apply(null,lat.concat([100])), W=600, H=64, n=lat.length, step=W/(Math.max(n,30)-1);
      var pts=lat.map(function(v,i){return (i*step).toFixed(1)+','+(H-4-(v/max)*(H-12)).toFixed(1);});
      svg.innerHTML='<polyline fill="none" stroke="var(--accent)" stroke-width="2" vector-effect="non-scaling-stroke" points="'+pts.join(' ')+'"/>';
      var s=lat.slice().sort(function(a,b){return a-b;});
      setText('lv-spark-note','Response time over the last '+n+' checks · median '+Math.round(s[n>>1])+' ms · max '+Math.round(s[n-1])+' ms');}
    function tick(){if(!lastOk){return;} var s=Math.round((Date.now()-lastOk)/1000);
      agoEl.textContent=s<5?'just now':s<60?s+'s ago':Math.round(s/60)+' min ago'; pill.classList.toggle('stale',s>90);}
    function pollApi(){if(!api||busy){return;} busy=true; if(!lastOk){agoEl.textContent='waking API…';}
      Promise.all([timed(api+'/health',75000), timed(api+'/model-info',75000).catch(function(){return null;})]).then(function(res){
        var h=res[0].json, info=res[1]&&res[1].json, ms=res[0].ms, ok=h.status==='healthy';
        lat.push(ms); if(lat.length>30){lat.shift();} spark(); lastOk=Date.now(); tick();
        setKpi('lv-status',h.status||'unknown',ok?'answering normally':(h.error||'check the service'),ok?'pass':'fail');
        setKpi('lv-latency',Math.round(ms)+' ms','/health round trip from your browser',ms<1500?'pass':'warn');
        setKpi('lv-model','v'+(h.model_version||'?'),info&&info.model_name||null,ok?'pass':'warn');
        var c=info&&info.service_git_commit?String(info.service_git_commit).slice(0,7):null;
        if(c){setKpi('lv-commit',c,'service build on Render','pass'); setText('dep-commit',c);}
        setText('dep-health',h.status||'unknown'); setText('dep-model',String(h.model_version||'—')); setText('dep-checked',new Date().toLocaleTimeString());
        var ap=$('api-pill'); if(ap){ap.innerHTML='<span class="dot-status '+(ok?'pass':'fail')+'"></span>API <b>'+e(h.status)+'</b>'+(ok?' · v'+e(h.model_version):'');}
      }).catch(function(err){
        setKpi('lv-status','unreachable',err&&err.name==='AbortError'?'no answer in 75 s (free plan may be waking)':'request failed','fail');
        setText('dep-health','unreachable'); pill.classList.add('stale'); if(!lastOk){agoEl.textContent='API unreachable';}
      }).then(function(){busy=false;});}
    function runStatus(r){return r.conclusion==='success'?'pass':(r.conclusion==null||r.conclusion==='cancelled'||r.conclusion==='skipped')?'warn':'fail';}
    function dur(r){var s=Math.round((new Date(r.updated_at)-new Date(r.run_started_at))/1000); if(!(s>=0)){return '—';}
      return s>=60?Math.floor(s/60)+'m '+String(s%60).padStart(2,'0')+'s':s+'s';}
    function when(iso){var d=new Date(iso); return isNaN(d)?'—':d.toLocaleString(undefined,{day:'2-digit',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit'});}
    function pollCi(){var body=$('ci-rows'); if(!body){return;}
      fetch(RUNS,{cache:'no-store'}).then(function(r){if(!r.ok){throw new Error('HTTP '+r.status);} return r.json();}).then(function(j){
        var runs=j.workflow_runs||[]; if(!runs.length){return;}
        body.innerHTML=runs.map(function(r){var word=(r.conclusion||r.status||'').replace(/_/g,' ');
          return '<tr><td><span class="status-chip '+runStatus(r)+'">'+e(word)+'</span></td><td><strong>'+e(r.name)+'</strong> #'+e(r.run_number)+'<br><small>'+e((r.display_title||'').slice(0,70))+'</small></td>'
            +'<td>'+e(r.head_branch)+'</td><td>'+e(r.event)+'</td><td><code>'+e((r.head_sha||'').slice(0,7))+'</code></td><td>'+e(when(r.run_started_at))+'</td>'
            +'<td class="num">'+(r.status==='completed'?dur(r):'running')+'</td><td><a href="'+e(r.html_url)+'" target="_blank" rel="noopener" aria-label="Open run">↗</a></td></tr>';}).join('');
        var ok=runs.filter(function(r){return r.conclusion==='success';}).length, first=runs[0];
        setKpi('ci-k-total',String(runs.length),'latest GitHub Actions runs','info');
        setKpi('ci-k-ok',ok+'/'+runs.length,'of the recent runs',ok===runs.length?'pass':'warn');
        setKpi('ci-k-latest',(first.conclusion||first.status||'').replace(/_/g,' '),first.name+' on '+first.head_branch,first.conclusion==='success'?'pass':'warn');
      }).catch(function(){/* rate-limited or offline: keep the last table */});}
    function stop(){timers.forEach(clearInterval); timers=[];}
    function start(){stop(); pollApi(); pollCi(); timers.push(setInterval(pollApi,30000), setInterval(pollCi,120000), setInterval(tick,1000));}
    if(local||!pill){return null;}
    pill.hidden=false; start();
    document.addEventListener('visibilitychange',function(){if(document.hidden){stop();}else{start();}});
    return {now:function(){pollApi(); pollCi();}};
  })();
  if(live&&document.body.dataset.mode!=='serve'){var rb=document.getElementById('refresh'), fresh=rb.cloneNode(true);
    rb.parentNode.replaceChild(fresh,rb); fresh.setAttribute('data-tip','Check the live API and CI now'); fresh.addEventListener('click',function(){live.now();});}
})();
"""


def render(d: dict) -> str:
    items = stages(d)
    counts = {k: sum(1 for s in items if s["status"] == k) for k in (PASS, WARN, FAIL)}
    overall = FAIL if counts[FAIL] else (WARN if counts[WARN] else PASS)
    overall_text = f"{counts[FAIL]} failing" if counts[FAIL] else (f"Healthy · {counts[WARN]} to review" if counts[WARN] else "All stages pass")
    live = d.get("live")
    if live:
        h = live.get("health") or {}
        ok = h.get("status") == "healthy"
        api_pill = (f'<span class="pill hide-sm" id="api-pill"><span class="dot-status {"pass" if ok else "fail"}"></span>API <b>{esc(h.get("status", "unreachable"))}</b>'
                    + (f" · v{esc(str(h.get('model_version')))}" if ok else "") + "</span>")
    else:
        api_pill = '<span class="pill hide-sm" id="api-pill" data-tip="Build with --live to check the live API"><span class="dot-status"></span>API not checked</span>'
    names = {pid: (name, ic) for pid, name, ic in NAV}
    nav = "".join(f'<div class="nav-group"><div class="nav-label">{esc(group)}</div>'
                  + "".join(f'<a href="#{pid}" data-page="{pid}">{icon(names[pid][1])}<span>{esc(names[pid][0])}</span></a>' for pid in pids)
                  + "</div>" for group, pids in NAV_GROUPS)
    leads = {
        "overview": ("Overview", "Health of the cardiometabolic risk model and its pipeline, from raw survey data to the governed release."),
        "pipeline": ("End-to-end flow", "Every stage with its status and the evidence it is read from."),
        "data-quality": ("Data quality", "Validation results, missing values and feature-level checks for the training data."),
        "performance": ("Model performance", "What drove model selection: the promotion gates first, then the supporting evidence."),
        "drift": ("Drift monitoring", "Whether production inputs still look like the training data, and what the retraining trigger decided."),
        "experiments": ("Experiments", "Training runs tracked in MLflow, including the drift-triggered retraining."),
        "registry": ("Model registry", "Registered versions, the champion and challenger, and the promotion review."),
        "cicd": ("CI/CD", "Automated checks on every change and deployments to the live API."),
        "reports": ("Reports", "Evidence files behind every number on this dashboard."),
        "settings": ("Settings", "Appearance, data source and printing."),
        "playground": ("API Playground", "Send a patient profile to the live prediction API and see exactly what it returns."),
    }
    actions = {
        "experiments": [("Open in MLflow", "mlflow", "mlflow"), ("View on DagsHub", "dagshub_experiments", "dagshub")],
        "registry": [("Open in MLflow", "mlflow_models", "mlflow"), ("View on DagsHub", "dagshub_models", "dagshub")],
        "data-quality": [("View DVC / data on DagsHub", "dagshub_data", "dagshub")],
        "playground": [("Live API docs (Swagger)", "api_docs", "docs")],
    }

    def head_actions(pid):
        acts = actions.get(pid)
        if not acts:
            return ""
        return '<div class="head-actions">' + "".join(
            f'<a class="btn link-btn" href="{esc(LINKS[k])}" target="_blank" rel="noopener">{icon(ic, 16)}<span>{esc(t)}</span>{icon("external", 13)}</a>'
            for t, k, ic in acts) + "</div>"
    grafana_url, grafana_sub = _grafana_sidebar_link(d)
    stack = [("DagsHub", "Repo & DVC data", LINKS["dagshub"], "dagshub"),
             ("MLflow UI", "Experiments & registry", LINKS["mlflow"], "mlflow"),
             ("Live API docs", "Swagger /docs", LINKS["api_docs"], "docs"),
             ("Grafana", grafana_sub, grafana_url, "grafana"),
             ("GitHub", "Repository", LINKS["repo"], "github")]
    stack_html = "".join(f'<a class="stack-link" href="{esc(url)}" target="_blank" rel="noopener" title="{esc(url)}">{icon(ic, 15)}'
                         f'<span><strong>{esc(t)}</strong><small>{esc(sub)}</small></span>{icon("external", 12)}</a>' for t, sub, url, ic in stack)
    bodies = {"overview": page_overview(d, items), "pipeline": page_pipeline(d, items), "data-quality": page_data_quality(d),
              "performance": page_performance(d), "drift": page_drift(d), "experiments": page_experiments(d), "registry": page_registry(d),
              "cicd": page_cicd(d), "reports": page_reports(d), "settings": page_settings(d), "playground": page_playground(d)}
    order = [pid for _, pids in NAV_GROUPS for pid in pids]
    pages = "".join(f'<section class="page" id="page-{pid}" aria-labelledby="h-{pid}"><div class="page-head"><div><h2 id="h-{pid}">{esc(leads[pid][0])}</h2>'
                    f'<p>{esc(leads[pid][1])}</p></div>{head_actions(pid)}</div>{bodies[pid]}</section>' for pid in order)
    built_iso = datetime.now(timezone.utc).isoformat() if d.get("generated") else ""
    cmd = "python -m scripts.build_pipeline_dashboard --live --registry --serve"
    commit = esc(d["commit"])
    return f"""<!doctype html><html lang="en" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Overview · MediSentinel MLOps</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body data-mode="{esc(d.get('mode', 'file'))}" data-built="{esc(built_iso)}" data-api="{esc((d.get('live') or {}).get('url') or LIVE_API)}">
<div class="app"><aside class="sidebar" aria-label="Main navigation">
<div class="brand"><span class="brand-mark">{icon('logo', 18)}</span><div><strong>MediSentinel</strong><small>MLOps observability</small></div></div>
<nav class="nav">{nav}</nav>
<div class="side-foot"><span class="mono">cardiometabolic-risk-model</span><br>commit <code>{commit}</code>
<div class="nav-label stack-label">MLOps stack</div><div class="stack">{stack_html}</div></div>
</aside><div class="backdrop"></div>
<div class="main"><div class="chrome"><header class="topbar">
<button class="btn menu-btn" id="menu" type="button" aria-label="Open navigation">{icon('menu')}</button>
<div class="crumbs"><span>MediSentinel</span><span>/</span><h1 id="page-title">Overview</h1></div>
<div class="top-right"><span class="pill"><span class="dot-status {overall}"></span>Pipeline <b>{esc(overall_text)}</b></span>{api_pill}
<span class="pill live-pill" id="live-pill" hidden data-tip="Live data is polled from your browser"><span class="dot-status live"></span>Live <b id="live-ago" class="mono">connecting…</b></span>
<span class="pill hide-sm" data-tip="Built {esc(d['generated'])} from commit {commit}">Built <b id="ago" class="mono">{esc(d['generated'])}</b></span>
<button class="btn" id="theme-toggle" type="button" aria-pressed="false"><span>Dark</span></button>
<button class="btn" id="refresh" type="button">{icon('refresh', 16)}<span>Refresh</span></button></div></header>
{stepper(d, items)}</div>
<main class="content">{pages}<p class="page-foot">Generated by scripts/build_pipeline_dashboard.py from commit <code>{commit}</code> on <span class="mono">{esc(d['generated'])}</span>. Awareness and education tool, not a medical diagnosis.</p></main></div></div>
<div id="tooltip" role="tooltip"></div>
<div class="toast" id="toast" role="status"><strong>Refresh the data</strong><p>This is a static file. Rebuild it from the repository root, or run it with --serve so this button rebuilds it.</p>
<pre>{esc(cmd)}</pre><div style="display:flex;gap:8px;margin-top:10px"><button class="btn" id="copy-cmd" type="button">Copy command</button><button class="btn" id="toast-close" type="button">Close</button></div></div>
<script>{JS}</script></body></html>"""


def serve(args) -> int:
    """Local server: GET / renders the page; POST /rebuild re-reads evidence (and live sources if enabled)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"page": None}

    def build():
        data = collect(args.root, live=args.live, registry=args.registry, api_url=args.api_url.rstrip("/"))
        data["mode"] = "serve"
        state["page"] = render(data).encode("utf-8")

    build()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body=b"", ctype="text/html; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.split("?")[0] in ("/", "/index.html"):
                self._send(200, state["page"])
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self):  # noqa: N802
            if self.path.startswith("/proxy/predict"):
                return self._proxy()
            if self.path == "/rebuild":
                try:
                    build()
                    self._send(204)
                except Exception as exc:  # report, never crash the server
                    self._send(500, str(exc).encode("utf-8"), "text/plain")
            else:
                self._send(404, b"Not found", "text/plain")

        def _proxy(self):
            """Forward the playground's request to an allowed API, so the browser avoids CORS."""
            base = (urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("base") or [""])[0].rstrip("/")
            target = urllib.parse.urlparse(base)
            allowed = {LINKS["api"].rstrip("/"), args.api_url.rstrip("/"), LIVE_API}
            if target.scheme not in ("http", "https") or not (base in allowed or target.hostname in ("localhost", "127.0.0.1")):
                return self._send(403, json.dumps({"proxy_error": f"{base or 'empty URL'} is not an allowed API"}).encode(), "application/json")
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 20000))
            req = urllib.request.Request(base + "/predict", data=body, method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "medisentinel-dashboard"})
            try:
                with urllib.request.urlopen(req, timeout=75) as r:
                    self._send(r.status, r.read(), "application/json")
            except urllib.error.HTTPError as exc:
                self._send(exc.code, exc.read(), "application/json")
            except Exception as exc:  # unreachable API: the page falls back to the simulation
                reason = getattr(exc, "reason", exc)
                text = "connection refused" if "10061" in str(reason) or "refused" in str(reason).lower() else str(reason)
                self._send(502, json.dumps({"proxy_error": f"{base} is not reachable ({text})"}).encode(), "application/json")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard at http://127.0.0.1:{args.port}  (Refresh rebuilds; Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root to read evidence from")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/pipeline_dashboard")
    parser.add_argument("--live", action="store_true", help="query the live API and recent GitHub Actions runs")
    parser.add_argument("--registry", action="store_true", help="read registered versions and runs from DagsHub MLflow")
    parser.add_argument("--api-url", default=LIVE_API)
    parser.add_argument("--serve", action="store_true", help="serve on localhost so the Refresh button rebuilds the data")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args(argv)
    if args.serve:
        return serve(args)
    data = collect(args.root, live=args.live, registry=args.registry, api_url=args.api_url.rstrip("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "index.html"
    target.write_text(render(data), encoding="utf-8", newline="\n")
    summary = {s["name"]: s["status"] for s in stages(data)}
    print(json.dumps({"dashboard": str(target), "stages": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
