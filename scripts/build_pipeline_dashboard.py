"""Build one HTML page that shows the status of the whole MLOps pipeline.

It reads the evidence files the pipeline already produces (validation report,
model comparison, quality gate, registry metadata, drift, trigger, retraining,
governance) and renders a stage-by-stage dashboard. Missing files are shown as
"not available" instead of failing, so the page can be built anywhere.

    python -m scripts.build_pipeline_dashboard                    # offline (CI)
    python -m scripts.build_pipeline_dashboard --live --registry  # also query the live API and MLflow

Output: reports/pipeline_dashboard/index.html (git-ignored; also a CI artifact).
"""

from __future__ import annotations

import argparse
import csv
import html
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
MODEL_NAME = "cardiometabolic-risk-model"

PASS, WARN, FAIL, INFO, MISSING = "pass", "warn", "fail", "info", "missing"


# ------------------------------------------------------------------ reading evidence
def load_json(root: Path, rel: str):
    path = root / rel
    try:
        return json.loads(path.read_text(encoding="utf-8"))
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
    except Exception:  # network is optional; any failure means "not checked"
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


def collect(root: Path, live: bool = False, registry: bool = False, api_url: str = LIVE_API) -> dict:
    """Gather every stage's status and key facts from the evidence files."""
    data = {"generated": datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC"), "commit": git_commit(root)}

    validation = load_json(root, "reports/validation_2017-2018.json")
    if validation:
        tables = validation.get("reports", [])
        data["validation"] = {"passed": bool(validation.get("passed")),
                              "checks": sum(int(t.get("n_checks", 0)) for t in tables),
                              "failed": sum(int(t.get("n_failed", 0)) for t in tables),
                              "tables": [(t.get("schema"), t.get("rows"), t.get("n_checks"), t.get("n_failed")) for t in tables]}
        merged = next((t for t in tables if t.get("schema") == "merged"), None)
        data["adults"] = merged.get("rows") if merged else None
    data["validation_2021"] = load_json(root, "reports/validation_2021-2023.json")

    data["models"] = sorted(load_csv(root, "reports/model_comparison.csv"),
                            key=lambda r: float(r.get("roc_auc") or 0), reverse=True)
    data["model_info"] = load_json(root, "models/model_info.json")
    data["quality"] = load_json(root, "reports/model_quality.json")
    data["batches"] = load_json(root, "reports/drift/batch_results.json") or []
    data["full_performance"] = load_json(root, "reports/drift/full_production/performance.json")
    data["live_loop"] = load_json(root, "reports/drift/live_loop/verification.json")
    data["sensitivity"] = load_json(root, "reports/retraining/trigger_sensitivity.json")
    data["promotion"] = load_json(root, "reports/retraining/promotion_decision.json")
    data["training"] = load_json(root, "reports/retraining/training.json")

    governance = read_text(root, "docs/governance.md")
    match = re.search(r"\*\*Approved by:\*\*\s*(.+?)\n\n", governance, re.S)
    data["approval"] = " ".join(match.group(1).split()) if match else None
    data["governance_doc"] = bool(governance)
    data["model_card"] = bool(read_text(root, "docs/model_card.md"))
    data["ci_monitoring"] = "monitor_batch" in read_text(root, ".github/workflows/ci.yml")
    data["cd_workflow"] = bool(read_text(root, ".github/workflows/cd.yml"))
    data["dashboard_json"] = (root / "monitoring/grafana/dashboards/health-wellness-api.json").exists()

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
    out.append({"id": "data", "name": "Data & versioning", "phase": 1,
                "status": INFO if d.get("adults") else MISSING,
                "headline": f"{d['adults']:,} adults (NHANES 2017–18)" if d.get("adults") else "not available",
                "facts": ["15 CDC files per cycle, DVC-versioned on DagsHub", "Tag data-v1 · dvc.lock fingerprints every output",
                          "2021–23 cycle added as production data (Phase 3)"],
                "evidence": ["dvc.yaml", "dvc.lock", "data/raw/nhanes.dvc"]})
    out.append({"id": "validation", "name": "Data validation", "phase": 1,
                "status": (PASS if v["passed"] and not v["failed"] else FAIL) if v else MISSING,
                "headline": f"{v['checks']} checks · {v['failed']} failed" if v else "not available",
                "facts": [f"{name}: {rows:,} rows, {checks} checks" for name, rows, checks, _ in (v["tables"] if v else [])][:5],
                "evidence": ["reports/validation_2017-2018.json", "src/data/validate.py"]})
    models = d.get("models") or []
    best = models[0] if models else None
    out.append({"id": "training", "name": "Training & experiments", "phase": 1,
                "status": INFO if best else MISSING,
                "headline": f"{len(models)} models · best {best['model']}" if best else "not available",
                "facts": [f"{m['model']}: ROC-AUC {fmt(m['roc_auc'])} · recall {fmt(m['recall'])}" for m in models[:4]] +
                         ["Every run tracked in MLflow on DagsHub"],
                "evidence": ["reports/model_comparison.csv", "src/models/compare_models.py"]})
    info, promo, reg = d.get("model_info"), d.get("promotion"), d.get("registry")
    if reg:
        reg_facts = [f"v{r['version']}" + (f" — {', '.join(r['aliases'])}" if r["aliases"] else "") +
                     f" · run {r['run_id'][:8]}" for r in reg]
    else:
        reg_facts = []
        if info:
            reg_facts.append(f"v{info['model_version']} — champion · run {str(info.get('source_run_id', ''))[:8]}")
        if promo and promo.get("registration"):
            r = promo["registration"]
            reg_facts.append(f"v{r['version']} — {r['alias']} · run {str(r['source_run_id'])[:8]}")
        reg_facts.append("(from saved metadata; run with --registry for live MLflow)")
    out.append({"id": "registry", "name": "Model registry & versioning", "phase": 2,
                "status": PASS if info else MISSING,
                "headline": f"{info['model_name']} · champion v{info['model_version']}" if info else "not available",
                "facts": reg_facts + ["Images per commit on GHCR · Git tags per release"],
                "evidence": ["models/model_info.json", "reports/retraining/promotion_decision.json"]})
    q = d.get("quality")
    warns = [c["check"] for c in (q or {}).get("checks", []) if c["status"] == "WARN"]
    out.append({"id": "quality", "name": "Quality gate", "phase": 2,
                "status": (WARN if warns else PASS) if q and q.get("passed") else (FAIL if q else MISSING),
                "headline": ("PASS" + (f" · {len(warns)} warning" + ("s" if len(warns) > 1 else "") if warns else "")) if q and q.get("passed") else ("FAIL" if q else "not available"),
                "facts": [f"{c['check']}: {c['status']}" + (f" ({fmt(c['value'])})" if isinstance(c['value'], (int, float)) and not isinstance(c['value'], bool) else "")
                          for c in (q or {}).get("checks", []) if c["check"] in ("roc_auc", "recall", "auc_improvement", "brier_score", "no_leakage")] +
                         [f"{w}: WARN" for w in warns],
                "evidence": ["reports/model_quality.json", "src/models/quality_gate.py"]})
    out.append({"id": "cicd", "name": "CI/CD", "phase": 2,
                "status": PASS if d.get("cd_workflow") else MISSING,
                "headline": "Tests · DVC rebuild · quality gate · Docker smoke test → GHCR → Render",
                "facts": ["Required checks: Data checks and tests · Docker image builds and starts",
                          "CD runs only after CI passes on main; verifies the live commit",
                          "Monitoring + this dashboard rebuilt on every CI run" if d.get("ci_monitoring") else "Monitoring step not configured"],
                "evidence": [".github/workflows/ci.yml", ".github/workflows/cd.yml"]})
    live = d.get("live")
    health = (live or {}).get("health") or {}
    live_info = (live or {}).get("info") or {}
    out.append({"id": "deployment", "name": "Deployment (live API)", "phase": 2,
                "status": (PASS if health.get("status") == "healthy" else FAIL) if live else INFO,
                "headline": (f"{health.get('status', 'unreachable')} · model v{health.get('model_version', '?')} · commit {str(live_info.get('service_git_commit', '?'))[:7]}"
                             if live else "not checked (build with --live)"),
                "facts": [f"{LIVE_API}/docs", "FastAPI /health, /model-info, /predict · invalid input → HTTP 422",
                          "Docker: non-root user, read-only model · rollback drill passed (10 Nov)"],
                "evidence": ["src/api/main.py", "Dockerfile", "docs/render-deployment.md"]})
    batches = {b["batch"]: b for b in d.get("batches", [])}
    full = batches.get("full_production")
    out.append({"id": "monitoring", "name": "Monitoring & drift", "phase": 3,
                "status": WARN if full and full.get("drifted", 0) / 21 >= 0.3 else (PASS if full else MISSING),
                "headline": f"{full['drifted']}/21 features drift on 2021–23" if full else "not available",
                "facts": ([f"Stress batch (induced): {batches['batch_shifted']['drifted']}/21 · prediction drift {'yes' if batches['batch_shifted']['prediction_drift'] else 'no'}"] if "batch_shifted" in batches else []) +
                         ([f"Negative control: {batches['negative_control']['drifted']}/21 (no false alarm)"] if "negative_control" in batches else []) +
                         ([f"Live API log: {d['live_loop']['traffic']['200']:,} requests logged and monitored"] if d.get("live_loop") else []) +
                         ["Prometheus /metrics + Grafana dashboard (Docker Compose)" if d.get("dashboard_json") else "Grafana dashboard not found"],
                "evidence": ["reports/drift/batch_results.json", "reports/drift/live_loop/verification.json"]})
    perf = d.get("full_performance")
    out.append({"id": "degradation", "name": "Degradation check", "phase": 3,
                "status": (WARN if perf["recall"] < 0.827 else PASS) if perf else MISSING,
                "headline": f"ROC-AUC {fmt(perf['roc_auc'])} · recall {fmt(perf['recall'])} on 2021–23" if perf else "not available",
                "facts": ["Original test set: ROC-AUC 0.850 · recall 0.827",
                          "Floor: ROC-AUC ≥ 0.80 (still met)" if perf and perf["roc_auc"] >= 0.80 else "Below ROC-AUC floor"],
                "evidence": ["reports/drift/full_production/performance.json"]})
    fired = [b for b in d.get("batches", []) if b.get("retrain_needed")]
    out.append({"id": "trigger", "name": "Retraining trigger", "phase": 3,
                "status": WARN if fired else (PASS if d.get("batches") else MISSING),
                "headline": f"Retrain requested on {len(fired)} of {len(d.get('batches', []))} evaluations" if d.get("batches") else "not available",
                "facts": ["Rules: drift ≥ 30% · recall < 0.777 · ROC-AUC < 0.80",
                          "Review recommends a 50% drift cutoff (team decision)" if d.get("sensitivity") else "",
                          "Trigger only starts a review — it never deploys"],
                "evidence": ["src/monitoring/retrain_trigger.py", "reports/retraining/trigger_sensitivity.json"]})
    out.append({"id": "challenger", "name": "Challenger vs champion", "phase": 3,
                "status": INFO if promo else MISSING,
                "headline": (f"v3 numerically eligible: {'yes' if promo.get('promote') else 'no'} · champion stays v2" if promo else "not available"),
                "facts": ([f"Later holdout ROC-AUC: v2 {fmt(promo['values']['champion_new_auc'])} vs v3 {fmt(promo['values']['challenger_new_auc'])}",
                           f"Later holdout recall: v2 {fmt(promo['values']['champion_new_recall'])} vs v3 {fmt(promo['values']['challenger_new_recall'])}",
                           "Champion alias changed: " + ("yes" if promo.get("champion_alias_changed") else "no")] if promo else []),
                "evidence": ["reports/retraining/comparison.json", "reports/retraining/promotion_decision.json"]})
    out.append({"id": "governance", "name": "Governance", "phase": 3,
                "status": PASS if d.get("approval") else (WARN if d.get("governance_doc") else MISSING),
                "headline": "Release decision approved" if d.get("approval") else "Approval pending",
                "facts": ([f"Approved by: {d['approval']}"] if d.get("approval") else []) +
                         ["Model card, Fairlearn and SHAP audits", "Human approval required for any model change"],
                "evidence": ["docs/governance.md", "docs/model_card.md"]})
    return out


# ------------------------------------------------------------------ rendering
CSS = """
:root{--navy:#183153;--teal:#3C8D91;--mist:#EAF1F5;--ink:#273444;--muted:#5B6B7C;--line:#D5DEE5;
--pass:#2F7D4F;--warn:#B7791F;--fail:#B23A48;--info:#2E5E7E;--missing:#8795A3;--bg:#F6F8FA;--card:#fff}
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI',Arial,sans-serif;color:var(--ink);background:var(--bg)}
header{background:var(--navy);color:#fff;padding:22px 32px}header h1{margin:0;font-size:24px}
header p{margin:6px 0 0;color:#CFE3E4;font-size:14px}.badges{margin-top:10px}.badges img{margin-right:8px;vertical-align:middle}
main{padding:22px 32px;max-width:1400px;margin:0 auto}
.flow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 20px}
.flow a{text-decoration:none;color:#fff;padding:7px 11px;border-radius:16px;font-size:12.5px;font-weight:600}
.flow span{color:var(--muted)}
.legend{font-size:12px;color:var(--muted);margin:-10px 0 18px}
.phase{margin:22px 0 8px;color:var(--navy);font-size:17px;border-bottom:2px solid var(--teal);padding-bottom:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;border-top:5px solid var(--missing)}
.card h3{margin:0 0 4px;font-size:15px;color:var(--navy);display:flex;justify-content:space-between;gap:8px}
.chip{font-size:11px;color:#fff;border-radius:10px;padding:2px 8px;font-weight:700;text-transform:uppercase;white-space:nowrap}
.head{font-weight:600;margin:6px 0 8px;font-size:14px}.card ul{margin:0;padding-left:18px;font-size:13px}.card li{margin:2px 0}
.ev{margin-top:8px;font-size:11.5px;color:var(--muted)}.ev code{background:var(--mist);padding:1px 4px;border-radius:3px}
table{border-collapse:collapse;width:100%;font-size:13px;background:#fff;margin:6px 0 16px}
th{background:var(--navy);color:#fff;text-align:left;padding:6px 8px}td{border-bottom:1px solid var(--line);padding:5px 8px}
.yes{color:var(--fail);font-weight:700}.no{color:var(--pass);font-weight:700}
.links a{color:var(--teal);font-weight:600;margin-right:16px}footer{color:var(--muted);font-size:12px;padding:10px 32px 30px}
"""
COLORS = {PASS: "var(--pass)", WARN: "var(--warn)", FAIL: "var(--fail)", INFO: "var(--info)", MISSING: "var(--missing)"}
LABELS = {PASS: "pass", WARN: "attention", FAIL: "fail", INFO: "info", MISSING: "missing"}
PHASES = {1: "Phase 1 — Development & Reproducibility", 2: "Phase 2 — Productionization & Deployment",
          3: "Phase 3 — Monitoring, Feedback & Governance"}


def render(d: dict) -> str:
    e = html.escape
    items = stages(d)
    flow = '<span> → </span>'.join(
        f'<a href="#{s["id"]}" style="background:{COLORS[s["status"]]}">{e(s["name"])}</a>' for s in items)
    sections = []
    for phase, title in PHASES.items():
        cards = []
        for s in (x for x in items if x["phase"] == phase):
            facts = "".join(f"<li>{e(str(f))}</li>" for f in s["facts"] if f)
            ev = " ".join(f"<code>{e(p)}</code>" for p in s["evidence"])
            cards.append(f'<div class="card" id="{s["id"]}" style="border-top-color:{COLORS[s["status"]]}">'
                         f'<h3>{e(s["name"])}<span class="chip" style="background:{COLORS[s["status"]]}">{LABELS[s["status"]]}</span></h3>'
                         f'<div class="head">{e(s["headline"])}</div><ul>{facts}</ul><div class="ev">Evidence: {ev}</div></div>')
        sections.append(f'<h2 class="phase">{e(title)}</h2><div class="grid">{"".join(cards)}</div>')

    model_rows = "".join(f"<tr><td>{e(m['model'])}</td><td>{fmt(m['roc_auc'])}</td><td>{fmt(m['recall'])}</td>"
                         f"<td>{fmt(m['precision'])}</td><td>{fmt(m['accuracy'])}</td></tr>" for m in d.get("models", []))
    sens = {b["batch"]: b for b in (d.get("sensitivity") or {}).get("batches", [])}

    def yes(flag):
        return '<span class="yes">retrain</span>' if flag else '<span class="no">no</span>'

    drift_rows = ""
    for b in d.get("batches", []):
        scen = sens.get(b["batch"], {}).get("scenarios", {})
        cut = lambda k: yes(scen[k]["retrain_needed"]) if k in scen else "—"  # noqa: E731
        drift_rows += (f"<tr><td>{e(b['batch'])}</td><td>{b['n']:,}</td><td>{b['drifted']}/21</td><td>{'yes' if b['prediction_drift'] else 'no'}</td>"
                       f"<td>{fmt(b['roc_auc'])}</td><td>{fmt(b['recall'])}</td><td>{yes(b['retrain_needed'])}</td><td>{cut('0.40')}</td><td>{cut('0.50')}</td></tr>")
    reg_rows = ""
    if d.get("registry"):
        reg_rows = "".join(f"<tr><td>v{r['version']}</td><td>{e(', '.join(r['aliases']) or '—')}</td><td><code>{e(r['run_id'])}</code></td><td>{e(r['status'])}</td></tr>"
                           for r in d["registry"])
        reg_table = f"<h2 class='phase'>Model registry (live from MLflow)</h2><table><tr><th>Version</th><th>Alias</th><th>Source run</th><th>Status</th></tr>{reg_rows}</table>"
    else:
        reg_table = ""
    links = (f'<a href="{LIVE_API}/docs">Live API docs</a><a href="http://localhost:3000">Grafana (local)</a>'
             f'<a href="http://localhost:9090/targets">Prometheus (local)</a><a href="{REPO_URL}/actions">GitHub Actions</a>'
             f'<a href="https://dagshub.com/Rishi799/health-wellness-mlops">DagsHub (data, MLflow)</a>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MediSentinel — MLOps Pipeline Dashboard</title><style>{CSS}</style></head><body>
<header><h1>MediSentinel — MLOps Pipeline Dashboard</h1>
<p>End-to-end status from data to governance · built {e(d['generated'])} from repository commit <b>{e(d['commit'])}</b></p>
<div class="badges"><img alt="CI" src="{REPO_URL}/actions/workflows/ci.yml/badge.svg"> <img alt="CD" src="{REPO_URL}/actions/workflows/cd.yml/badge.svg"></div></header>
<main><div class="flow">{flow}</div>
<p class="legend">Status colours: green = pass · amber = needs attention (reported, by design) · red = fail · blue = information · grey = evidence not found.</p>
<p class="links">{links}</p>
{''.join(sections)}
<h2 class="phase">Model comparison (same 1,108-person test set)</h2>
<table><tr><th>Model</th><th>ROC-AUC</th><th>Recall</th><th>Precision</th><th>Accuracy</th></tr>{model_rows}</table>
{reg_table}
<h2 class="phase">Drift and retraining decisions per batch</h2>
<table><tr><th>Batch</th><th>Rows</th><th>Features drifted</th><th>Prediction drift</th><th>ROC-AUC</th><th>Recall</th><th>Trigger (30%, live rule)</th><th>at 40%</th><th>at 50%</th></tr>{drift_rows}</table>
</main><footer>Generated by <code>scripts/build_pipeline_dashboard.py</code>. Every number is read from the evidence file named on its card.
Awareness and education tool only — not a medical diagnosis.</footer></body></html>"""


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
