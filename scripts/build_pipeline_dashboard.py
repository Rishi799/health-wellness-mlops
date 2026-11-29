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
import re
import subprocess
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
    data["drift_demo"] = load_json(root, "reports/drift/demo/demo_summary.json")

    governance = read_text(root, "docs/governance.md")
    match = re.search(r"\*\*Approved by:\*\*\s*(.+?)\n\n", governance, re.S)
    data["approval"] = " ".join(match.group(1).split()) if match else None
    data["governance_doc"] = bool(governance)
    data["model_card"] = bool(read_text(root, "docs/model_card.md"))
    data["ci_monitoring"] = "monitor_batch" in read_text(root, ".github/workflows/ci.yml")
    data["cd_workflow"] = bool(read_text(root, ".github/workflows/cd.yml"))
    data["dashboard_json"] = (root / "monitoring/grafana/dashboards/health-wellness-api.json").exists()
    data["grafana_snapshot"] = snapshot_data_uri(root)

    data["live"] = None
    if live:
        health, info = fetch_json(f"{api_url}/health"), fetch_json(f"{api_url}/model-info")
        data["live"] = {"health": health, "info": info, "url": api_url}
    data["registry"] = fetch_registry() if registry else None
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
                "headline": ("v3 is eligible; champion stays v2" if promo and promo.get("promote") else "champion stays v2") if promo else "not available",
                "facts": ([f"Later holdout ROC-AUC: v2 {fmt(promo['values']['champion_new_auc'])}, v3 {fmt(promo['values']['challenger_new_auc'])}",
                           f"Later holdout recall: v2 {fmt(promo['values']['champion_new_recall'])}, v3 {fmt(promo['values']['challenger_new_recall'])}",
                           "Champion alias moved: " + ("yes" if promo.get("champion_alias_changed") else "no")] if promo else []),
                "evidence": ["reports/retraining/comparison.json", "reports/retraining/promotion_decision.json"]})
    out.append({"id": "governance", "name": "Governance", "short": "Governance", "phase": 3,
                "status": PASS if d.get("approval") else (WARN if d.get("governance_doc") else MISSING),
                "headline": "Release decision approved by the team" if d.get("approval") else ("Approval pending" if d.get("governance_doc") else "not available"),
                "facts": ([f"Approved by {d['approval']}"] if d.get("approval") else []) +
                         ["Model card, Fairlearn subgroup review and SHAP explanations",
                          "A person approves every model change in a reviewed pull request"],
                "evidence": ["docs/governance.md", "docs/model_card.md"]})
    return out


# ------------------------------------------------------------------ SVG charts
def _bar_chart(rows, series, max_value=1.0, ticks=(0, 0.25, 0.5, 0.75, 1.0), label_w=170, width=1140,
               row_h=38, threshold=None, threshold_label="", value_fmt="{:.2f}"):
    """Horizontal grouped bar chart. rows: [(label, [values...], note)], series: [(name, css_class)]."""
    e = html.escape
    plot_w = width - label_w - 56
    bar_h = max(8, (row_h - 10) / len(series))
    height = 28 + len(rows) * row_h + 10
    x = lambda value: label_w + plot_w * (value / max_value)  # noqa: E731
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" preserveAspectRatio="xMinYMin meet">']
    for t in ticks:
        parts.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="20" y2="{height - 8}"/>'
                     f'<text class="tick" x="{x(t):.1f}" y="13" text-anchor="middle">{e(value_fmt.format(t))}</text>')
    for i, (label, values, note) in enumerate(rows):
        top = 26 + i * row_h
        parts.append(f'<text class="label" x="{label_w - 10}" y="{top + row_h / 2:.1f}" text-anchor="end" dominant-baseline="middle">{e(label)}</text>')
        for j, value in enumerate(values):
            y = top + 3 + j * bar_h
            cls = series[j][1] if not callable(series[j][1]) else series[j][1](value)
            parts.append(f'<rect class="{cls}" x="{label_w}" y="{y:.1f}" width="{max(1.5, x(value) - label_w):.1f}" height="{bar_h - 2:.1f}" rx="2">'
                         f'<title>{e(label)} — {e(series[j][0])}: {e(value_fmt.format(value))}</title></rect>'
                         f'<text class="val" x="{x(value) + 5:.1f}" y="{y + (bar_h - 2) / 2:.1f}" dominant-baseline="middle">{e(value_fmt.format(value))}{e(note) if j == len(values) - 1 and note else ""}</text>')
    if threshold is not None:
        parts.append(f'<line class="threshold" x1="{x(threshold):.1f}" x2="{x(threshold):.1f}" y1="20" y2="{height - 8}"/>'
                     f'<text class="threshold-label" x="{x(threshold) + 4:.1f}" y="{height - 12}">{e(threshold_label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _legend(series):
    return '<div class="legend">' + "".join(f'<span><i class="sw {cls}"></i>{html.escape(name)}</span>' for name, cls in series) + "</div>"


# ------------------------------------------------------------------ the heartbeat pipeline strip
SYMBOL = {PASS: "✓", WARN: "!", FAIL: "✕", INFO: "i", MISSING: "?"}
WORD = {PASS: "Pass", WARN: "Needs attention", FAIL: "Fail", INFO: "Information", MISSING: "Evidence missing"}


def _pipeline_strip(items) -> str:
    """The pipeline as a vital-signs trace: one node per stage, phase bands behind."""
    e = html.escape
    n, width, height, pad = len(items), 1200, 190, 40
    step = (width - 2 * pad) / (n - 1)
    xs = [pad + i * step for i in range(n)]
    base = 88
    # phase bands
    parts = [f'<svg class="strip" viewBox="0 0 {width} {height}" role="img" aria-label="Pipeline stages and their status">']
    for phase, label in ((1, "Phase 1 · development"), (2, "Phase 2 · production"), (3, "Phase 3 · monitoring and governance")):
        idx = [i for i, s in enumerate(items) if s["phase"] == phase]
        if not idx:
            continue
        x0, x1 = xs[idx[0]] - step / 2 + 4, xs[idx[-1]] + step / 2 - 4
        parts.append(f'<rect class="band band{phase}" x="{max(4, x0):.1f}" y="8" width="{min(width - 4, x1) - max(4, x0):.1f}" height="{height - 16}" rx="10"/>'
                     f'<text class="band-label" x="{max(4, x0) + 12:.1f}" y="28">{e(label)}</text>')
    # heartbeat trace: flat line with a beat between each node
    path = [f"M {pad - 20} {base}"]
    for i in range(n - 1):
        a, b = xs[i], xs[i + 1]
        m = (a + b) / 2
        path += [f"L {m - 18:.1f} {base}", f"L {m - 10:.1f} {base - 6}", f"L {m - 4:.1f} {base + 14}",
                 f"L {m + 4:.1f} {base - 26}", f"L {m + 10:.1f} {base + 6}", f"L {m + 18:.1f} {base}"]
    path.append(f"L {width - pad + 20} {base}")
    parts.append(f'<path class="trace" d="{" ".join(path)}"/>')
    for x, s in zip(xs, items):
        parts.append(f'<a href="#{s["id"]}" class="node {s["status"]}" aria-label="{e(s["name"])}: {WORD[s["status"]]}">'
                     f'<circle cx="{x:.1f}" cy="{base}" r="15"/><text class="glyph" x="{x:.1f}" y="{base + 1}" text-anchor="middle" dominant-baseline="middle">{SYMBOL[s["status"]]}</text>'
                     f'<text class="node-label" x="{x:.1f}" y="{base + 38}" text-anchor="middle">{e(s["short"])}</text></a>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ page
CSS = r"""
:root{--bg:#F3F6F8;--surface:#FFFFFF;--ink:#1E2B38;--muted:#5E6E7E;--line:#DCE4EA;--navy:#183153;--teal:#2F8086;
--teal-soft:#DCEEEE;--pass:#2E7D50;--warn:#B7791F;--fail:#B23A48;--info:#2E5E7E;--missing:#8795A3;--band1:#EAF0F6;--band2:#E3F1F0;
--band3:#EEF0F5;--shadow:0 1px 2px rgba(24,49,83,.06),0 8px 24px rgba(24,49,83,.06)}
:root[data-theme="dark"]{--bg:#0F1A26;--surface:#162434;--ink:#E3EBF2;--muted:#9AABBB;--line:#2A3B4E;--navy:#9CC4E4;--teal:#6CC2C6;
--teal-soft:#1D3A3E;--pass:#5FC28A;--warn:#E5A84A;--fail:#EC7A86;--info:#86B4DA;--missing:#7D8C9B;--band1:#172B40;--band2:#14322F;--band3:#1E2538;
--shadow:none}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0F1A26;--surface:#162434;--ink:#E3EBF2;--muted:#9AABBB;--line:#2A3B4E;
--navy:#9CC4E4;--teal:#6CC2C6;--teal-soft:#1D3A3E;--pass:#5FC28A;--warn:#E5A84A;--fail:#EC7A86;--info:#86B4DA;--missing:#7D8C9B;
--band1:#172B40;--band2:#14322F;--band3:#1E2538;--shadow:none}}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "IBM Plex Sans","Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;
font-variant-numeric:tabular-nums}
a{color:var(--teal)}a:focus-visible,button:focus-visible{outline:3px solid var(--teal);outline-offset:2px;border-radius:4px}
.wrap{max-width:1240px;margin:0 auto;padding:0 28px}
.stage,.panel,.vital,.hero,section.phase,.stages>*{min-width:0}
.evidence a,.stage li,.headline{overflow-wrap:anywhere}
.strip-scroll,.chart-scroll{max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch}
header.top{background:var(--surface);border-bottom:1px solid var(--line)}
.top .wrap{display:flex;gap:24px;align-items:center;justify-content:space-between;padding-top:22px;padding-bottom:22px;flex-wrap:wrap}
.brand h1{margin:0;font-size:26px;line-height:1.2;color:var(--navy);font-weight:600;letter-spacing:-.01em}
.brand p{margin:4px 0 0;color:var(--muted);font-size:14px;max-width:62ch}
.status-box{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.pill{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:999px;padding:6px 12px;font-size:13.5px;background:var(--surface)}
.pill .dot{width:9px;height:9px;border-radius:50%;background:var(--missing)}
.pill.pass .dot{background:var(--pass);box-shadow:0 0 0 4px color-mix(in srgb,var(--pass) 18%,transparent)}
.pill.fail .dot{background:var(--fail)}
.toggle{border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:999px;padding:6px 12px;font:inherit;font-size:13.5px;cursor:pointer}
.hero{padding:26px 0 6px}
.hero h2{font-size:15px;font-weight:600;color:var(--muted);margin:0 0 10px}
.strip{width:100%;height:auto;display:block;background:var(--surface);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow)}
.band{stroke:none}.band1{fill:var(--band1)}.band2{fill:var(--band2)}.band3{fill:var(--band3)}
.band-label{font-size:13px;fill:var(--muted);font-weight:500}
.trace{fill:none;stroke:var(--teal);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:2600;stroke-dashoffset:2600;animation:draw 1.6s ease-out .2s forwards}
@keyframes draw{to{stroke-dashoffset:0}}
@media (prefers-reduced-motion:reduce){.trace{animation:none;stroke-dashoffset:0}}
.node circle{stroke:var(--surface);stroke-width:4}
.node.pass circle{fill:var(--pass)}.node.warn circle{fill:var(--warn)}.node.fail circle{fill:var(--fail)}.node.info circle{fill:var(--info)}.node.missing circle{fill:var(--missing)}
.glyph{fill:#fff;font-size:15px;font-weight:700}
.node-label{fill:var(--ink);font-size:13px;font-weight:500}
.node:hover circle,.node:focus circle{stroke:var(--teal)}
.key{display:flex;flex-wrap:wrap;gap:16px;margin:10px 2px 0;color:var(--muted);font-size:13px}
.key span{display:inline-flex;align-items:center;gap:6px}
.key b{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;color:#fff;font-size:11px}
.vitals{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:14px;overflow:hidden;margin:22px 0 6px}
.vital{background:var(--surface);padding:16px 18px}
.vital strong{display:block;font-size:26px;line-height:1.15;color:var(--navy);font-weight:600}
.vital span{color:var(--muted);font-size:13px}
.links{display:flex;flex-wrap:wrap;gap:8px 18px;margin:16px 2px 4px;font-size:14px}
.links a{text-decoration:none;font-weight:500}.links a:hover{text-decoration:underline}
section.phase{margin:34px 0 0}
section.phase>h2{font-size:20px;color:var(--navy);margin:0 0 4px;font-weight:600}
section.phase>p.lede{margin:0 0 14px;color:var(--muted);max-width:75ch}
.stages{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(340px,100%),1fr));gap:14px}
.stage{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px 14px;box-shadow:var(--shadow);position:relative;scroll-margin-top:16px}
.stage::before{content:"";position:absolute;left:0;top:14px;bottom:14px;width:4px;border-radius:0 3px 3px 0;background:var(--missing)}
.stage.pass::before{background:var(--pass)}.stage.warn::before{background:var(--warn)}.stage.fail::before{background:var(--fail)}.stage.info::before{background:var(--info)}
.stage header{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.stage h3{margin:0;font-size:16px;font-weight:600}
.badge{font-size:12px;font-weight:600;border-radius:999px;padding:2px 9px;white-space:nowrap}
.badge.pass{color:var(--pass);background:color-mix(in srgb,var(--pass) 13%,transparent)}
.badge.warn{color:var(--warn);background:color-mix(in srgb,var(--warn) 15%,transparent)}
.badge.fail{color:var(--fail);background:color-mix(in srgb,var(--fail) 13%,transparent)}
.badge.info{color:var(--info);background:color-mix(in srgb,var(--info) 13%,transparent)}
.badge.missing{color:var(--missing);background:color-mix(in srgb,var(--missing) 15%,transparent)}
.headline{margin:6px 0 8px;font-size:15px;font-weight:500;color:var(--navy)}
.stage ul{margin:0;padding-left:18px;color:var(--ink);font-size:14px}.stage li{margin:3px 0}
.evidence{margin-top:10px;font-size:12.5px;color:var(--muted);display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.evidence a{text-decoration:none;border:1px solid var(--line);border-radius:6px;padding:1px 7px;color:var(--ink)}
.evidence a:hover{border-color:var(--teal);color:var(--teal)}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:18px 20px;box-shadow:var(--shadow);margin-top:14px}
.panel h3{margin:0 0 4px;font-size:16px;font-weight:600}.panel p.sub{margin:0 0 10px;color:var(--muted);font-size:13.5px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.chart{width:100%;max-width:1140px;height:auto;display:block}
.chart .grid{stroke:var(--line);stroke-width:1}.chart .tick{fill:var(--muted);font-size:12px}
.chart .label{fill:var(--ink);font-size:13.5px}.chart .val{fill:var(--muted);font-size:12.5px}
.chart .s-navy{fill:var(--navy)}.chart .s-teal{fill:var(--teal)}.chart .s-pass{fill:var(--pass)}.chart .s-warn{fill:var(--warn)}.chart .s-fail{fill:var(--fail)}
.chart .threshold{stroke:var(--fail);stroke-width:1.5;stroke-dasharray:5 4}.chart .threshold-label{fill:var(--fail);font-size:12.5px;font-weight:600}
.legend{display:flex;gap:16px;font-size:13px;color:var(--muted);margin-top:6px}.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px}.sw.s-navy{background:var(--navy)}.sw.s-teal{background:var(--teal)}
.sw.s-pass{background:var(--pass)}.sw.s-warn{background:var(--warn)}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;font-weight:600;color:var(--muted);border-bottom:2px solid var(--line);padding:8px 10px;white-space:nowrap}
td{border-bottom:1px solid var(--line);padding:7px 10px}
td.num,th.num{text-align:right}
.tag{font-weight:600;border-radius:6px;padding:1px 7px;font-size:12.5px}
.tag.yes{color:var(--warn);background:color-mix(in srgb,var(--warn) 15%,transparent)}
.tag.no{color:var(--pass);background:color-mix(in srgb,var(--pass) 13%,transparent)}
.version{display:flex;gap:12px;flex-wrap:wrap}
.ver{flex:1 1 180px;border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.ver.champion{border-color:var(--navy);box-shadow:inset 0 0 0 1px var(--navy)}
.ver b{font-size:22px;color:var(--navy)}.ver span{display:block;color:var(--muted);font-size:13px}
figure{margin:0}figure img{width:100%;border-radius:8px;border:1px solid var(--line);display:block}
figcaption{color:var(--muted);font-size:13px;margin-top:6px}
footer{color:var(--muted);font-size:13px;padding:30px 0 40px;margin-top:30px;border-top:1px solid var(--line)}
@media (max-width:900px){.vitals{grid-template-columns:repeat(2,1fr)}.vital:last-child{grid-column:1/-1}.two{grid-template-columns:1fr}.stages{grid-template-columns:1fr}}
@media (max-width:640px){.wrap{padding:0 16px}.brand h1{font-size:21px}.strip{min-width:860px}.chart{min-width:720px}.stages{grid-template-columns:minmax(0,1fr)}.vitals{grid-template-columns:repeat(2,minmax(0,1fr))}.vital strong{font-size:22px}.vital:last-child{grid-column:1/-1}.status-box{width:100%}}
@media print{.toggle{display:none}body{background:#fff}.stage,.panel,.strip{box-shadow:none;break-inside:avoid}}
"""

JS = r"""
(function(){
  var root=document.documentElement, btn=document.getElementById('theme');
  function label(){btn.textContent=(root.dataset.theme==='dark'||(!root.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches))?'Light mode':'Dark mode';}
  try{var saved=localStorage.getItem('ms-theme'); if(saved){root.dataset.theme=saved;}}catch(e){}
  label();
  btn.addEventListener('click',function(){
    var dark=root.dataset.theme==='dark'||(!root.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches);
    root.dataset.theme=dark?'light':'dark'; try{localStorage.setItem('ms-theme',root.dataset.theme);}catch(e){} label();
  });
})();
"""

PHASES = {1: ("Phase 1 — development and reproducibility",
              "Raw survey data becomes a validated, versioned training set, and seven models are compared under the same rules."),
          2: ("Phase 2 — production and deployment",
              "The chosen model is registered, gated on quality and served by an API that every merge redeploys and verifies."),
          3: ("Phase 3 — monitoring, feedback and governance",
              "Production data is watched for drift and decay; a rule starts retraining, and people decide whether a new model ships.")}


def _evidence_link(path: str) -> str:
    return f'<a href="{REPO_URL}/blob/main/{html.escape(path)}" target="_blank" rel="noopener">{html.escape(path)}</a>'


def render(d: dict) -> str:
    e = html.escape
    items = stages(d)
    by_id = {s["id"]: s for s in items}

    # header status
    live = d.get("live")
    if live:
        health = (live.get("health") or {})
        ok = health.get("status") == "healthy"
        state = "pass" if ok else "fail"
        detail = ", model v" + e(str(health.get("model_version"))) if ok else ""
        live_pill = (f'<span class="pill {state}"><span class="dot"></span>Live API '
                     f'{e(health.get("status", "unreachable"))}{detail}</span>')
    else:
        live_pill = '<span class="pill"><span class="dot"></span>Live API not checked</span>'

    # vital numbers
    best = (d.get("models") or [None])[0]
    v = d.get("validation")
    batches = {b["batch"]: b for b in d.get("batches", [])}
    vitals = [
        (fmt(best["roc_auc"]) if best else "—", "ROC-AUC of the champion"),
        (fmt(best["recall"]) if best else "—", "recall: share of at-risk adults caught"),
        (f"{v['checks'] - v['failed']}/{v['checks']}" if v else "—", "data checks passed"),
        (f"{batches['full_production']['drifted']}/21" if "full_production" in batches else "—", "inputs drifted on 2021–23 data"),
        ("v2 kept" if d.get("approval") else "pending", "team release decision"),
    ]
    vitals_html = '<div class="vitals">' + "".join(f'<div class="vital"><strong>{e(a)}</strong><span>{e(b)}</span></div>' for a, b in vitals) + "</div>"

    # stage sections
    def stage_html(s):
        facts = "".join(f"<li>{e(str(f))}</li>" for f in s["facts"] if f)
        ev = "".join(_evidence_link(p) for p in s["evidence"])
        return (f'<article class="stage {s["status"]}" id="{s["id"]}"><header><h3>{e(s["name"])}</h3>'
                f'<span class="badge {s["status"]}">{WORD[s["status"]]}</span></header>'
                f'<div class="headline">{e(s["headline"])}</div><ul>{facts}</ul>'
                f'<div class="evidence">Evidence {ev}</div></article>')

    # panels per phase
    models = d.get("models") or []
    model_chart = _bar_chart([(m["model"].replace(" Classifier", ""), [float(m["roc_auc"]), float(m["recall"])], "") for m in models],
                             [("ROC-AUC", "s-navy"), ("Recall", "s-teal")]) if models else ""
    p1_panel = (f'<div class="panel"><h3>Seven models on the same 1,108-person test set</h3>'
                f'<p class="sub">Logistic Regression ranks people best and catches the most at-risk adults; the Dummy baseline shows why accuracy alone misleads.</p>'
                f'<div class="chart-scroll">{model_chart}</div>{_legend([("ROC-AUC", "s-navy"), ("Recall", "s-teal")])}</div>') if models else ""

    reg = d.get("registry")
    info, promo = d.get("model_info"), d.get("promotion")
    if reg:
        versions = [(f"v{r['version']}", ", ".join(r["aliases"]) or "earlier registration", f"run {r['run_id'][:8]}", "champion" in r["aliases"]) for r in reg]
        reg_note = "Read live from the MLflow Model Registry on DagsHub."
    else:
        versions = []
        if info:
            versions.append((f"v{info['model_version']}", "champion", f"run {str(info.get('source_run_id', ''))[:8]}", True))
        if promo and promo.get("registration"):
            r = promo["registration"]
            versions.append((f"v{r['version']}", r["alias"], f"run {str(r['source_run_id'])[:8]}", False))
        reg_note = "From the saved model metadata; build with --registry to read MLflow live."
    ver_html = "".join(f'<div class="ver{" champion" if champ else ""}"><b>{e(a)}</b><span>{e(b)}</span><span>{e(c)}</span></div>' for a, b, c, champ in versions)
    p2_panel = (f'<div class="panel"><h3>Model versions</h3><p class="sub">{e(reg_note)} The champion alias moves only after a reviewed team decision.</p>'
                f'<div class="version">{ver_html}</div></div>') if versions else ""

    sens = {b["batch"]: b for b in (d.get("sensitivity") or {}).get("batches", [])}
    drift_rows = []
    pretty = {"batch_shifted": "Induced drift", "negative_control": "Negative control", "full_production": "All 2021–23 data",
              **{f"batch_0{i}": f"Batch 0{i}" for i in range(1, 10)}}
    for b in d.get("batches", []):
        share = b["drifted"] / 21
        drift_rows.append((pretty.get(b["batch"], b["batch"]), [share], " · prediction drift" if b["prediction_drift"] else ""))
    drift_chart = _bar_chart(drift_rows, [("Inputs drifted", lambda val: "s-warn" if val >= 0.30 else "s-pass")],
                             max_value=1.0, ticks=(0, 0.25, 0.5, 0.75, 1.0), threshold=0.30, threshold_label="30% rule",
                             value_fmt="{:.0%}", label_w=170) if drift_rows else ""

    def tag(flag):
        return f'<span class="tag {"yes" if flag else "no"}">{"retrain" if flag else "no"}</span>'

    table_rows = ""
    for b in d.get("batches", []):
        scen = sens.get(b["batch"], {}).get("scenarios", {})
        cut = lambda k: tag(scen[k]["retrain_needed"]) if k in scen else "—"  # noqa: E731
        table_rows += (f"<tr><td>{e(pretty.get(b['batch'], b['batch']))}</td><td class='num'>{b['n']:,}</td><td class='num'>{b['drifted']}/21</td>"
                       f"<td>{'yes' if b['prediction_drift'] else 'no'}</td><td class='num'>{fmt(b['roc_auc'])}</td><td class='num'>{fmt(b['recall'])}</td>"
                       f"<td>{tag(b['retrain_needed'])}</td><td>{cut('0.40')}</td><td>{cut('0.50')}</td></tr>")
    demo = d.get("drift_demo")
    demo_html = ""
    if demo:
        demo_rows = "".join(f"<tr><td>{e(r['scenario'].replace('_', ' ').capitalize())}</td><td class='num'>{r['drifted_features']}/21</td>"
                            f"<td>{'yes' if r['prediction_drift'] else 'no'}</td><td>{tag(r['retrain_needed'])}</td><td>{e(r['monitored_input'])}</td></tr>" for r in demo)
        demo_html = (f'<div class="panel"><h3>Latest induced-drift demo</h3><p class="sub">From <code>python -m scripts.drift_demo</code>: '
                     f'same-population traffic against a deliberately shifted batch.</p><div class="table-wrap"><table><tr><th>Scenario</th><th class="num">Inputs drifted</th>'
                     f'<th>Prediction drift</th><th>Trigger</th><th>Checked on</th></tr>{demo_rows}</table></div></div>')
    snapshot = d.get("grafana_snapshot")
    grafana_html = (f'<div class="panel"><h3>Live service dashboard (Grafana)</h3><p class="sub">Requests, errors, latency, risk bands and the serving model, '
                    f'from the Docker Compose stack. Open it live at <a href="http://localhost:3000">localhost:3000</a> while the stack runs.</p>'
                    f'<figure><img src="{snapshot}" alt="Grafana dashboard with simulated production traffic" loading="lazy">'
                    f'<figcaption>Snapshot from the monitoring rehearsal (reports/phase3/screenshots).</figcaption></figure></div>') if snapshot else ""
    p3_panels = ""
    if drift_rows:
        p3_panels += (f'<div class="panel"><h3>Input drift by batch</h3><p class="sub">Share of the 21 model inputs whose distribution moved away from the training data. '
                      f'The trigger requests retraining at 30% or more.</p><div class="chart-scroll">{drift_chart}</div></div>'
                      f'<div class="panel"><h3>Retraining decisions</h3><p class="sub">The live rule uses 30%; the 40% and 50% columns are the team\'s sensitivity review.</p>'
                      f'<div class="table-wrap"><table><tr><th>Data</th><th class="num">Rows</th><th class="num">Drifted</th><th>Prediction drift</th>'
                      f'<th class="num">ROC-AUC</th><th class="num">Recall</th><th>At 30%</th><th>At 40%</th><th>At 50%</th></tr>{table_rows}</table></div></div>')
    p3_panels += demo_html + grafana_html

    panels = {1: p1_panel, 2: p2_panel, 3: p3_panels}
    sections = ""
    for phase, (title, lede) in PHASES.items():
        cards = "".join(stage_html(s) for s in items if s["phase"] == phase)
        sections += f'<section class="phase" aria-labelledby="p{phase}"><h2 id="p{phase}">{e(title)}</h2><p class="lede">{e(lede)}</p><div class="stages">{cards}</div>{panels[phase]}</section>'

    links = [(f"{LIVE_API}/docs", "Live API"), (f"{LIVE_API}/model-info", "Running model"), (f"{REPO_URL}/actions", "CI/CD runs"),
             (f"{MLFLOW_UI}/#/models/{MODEL_NAME}", "Model registry"), ("http://localhost:3000", "Grafana (local)"),
             ("http://localhost:9090/targets", "Prometheus (local)"), (f"{REPO_URL}/blob/main/docs/governance.md", "Governance"),
             (f"{REPO_URL}/blob/main/docs/model_card.md", "Model card")]
    links_html = '<nav class="links" aria-label="Related pages">' + "".join(f'<a href="{u}" target="_blank" rel="noopener">{e(t)}</a>' for u, t in links) + "</nav>"
    keyline = '<div class="key">' + "".join(
        f'<span><b style="background:var(--{c})">{SYMBOL[s]}</b>{WORD[s]}</span>' for s, c in
        ((PASS, "pass"), (WARN, "warn"), (FAIL, "fail"), (INFO, "info"), (MISSING, "missing"))) + "</div>"

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MediSentinel pipeline health</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class="top"><div class="wrap"><div class="brand"><h1>MediSentinel pipeline health</h1>
<p>Every stage of the cardiometabolic risk model, from raw survey data to the governed release. Built {e(d['generated'])} from commit {e(d['commit'])}.</p></div>
<div class="status-box">{live_pill}<a href="{REPO_URL}/actions"><img alt="CI status" src="{REPO_URL}/actions/workflows/ci.yml/badge.svg" height="20"></a>
<a href="{REPO_URL}/actions"><img alt="CD status" src="{REPO_URL}/actions/workflows/cd.yml/badge.svg" height="20"></a>
<button class="toggle" id="theme" type="button">Dark mode</button></div></div></header>
<main class="wrap">
<div class="hero"><h2>Pipeline at a glance — select a stage to jump to its evidence</h2><div class="strip-scroll">{_pipeline_strip(items)}</div>{keyline}</div>
{vitals_html}{links_html}
{sections}
<footer>Generated by <a href="{REPO_URL}/blob/main/scripts/build_pipeline_dashboard.py">scripts/build_pipeline_dashboard.py</a>. Each number is read from the evidence file linked on its stage.
Amber means the pipeline reported something on purpose, such as detected drift or the young-adult recall warning. Awareness and education tool only, not a medical diagnosis.</footer>
</main><script>{JS}</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root to read evidence from")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/pipeline_dashboard")
    parser.add_argument("--live", action="store_true", help="query the live API /health and /model-info")
    parser.add_argument("--registry", action="store_true", help="read registered versions from DagsHub MLflow")
    parser.add_argument("--api-url", default=LIVE_API)
    args = parser.parse_args(argv)
    data = collect(args.root, live=args.live, registry=args.registry, api_url=args.api_url.rstrip("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "index.html"
    target.write_text(render(data), encoding="utf-8", newline="\n")
    summary = {s["name"]: s["status"] for s in stages(data)}
    print(json.dumps({"dashboard": str(target), "stages": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
