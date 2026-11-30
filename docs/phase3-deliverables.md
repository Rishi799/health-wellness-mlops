# Phase 3 deliverables — what to show and how

The review asks for four things. This page maps each one to the live demo, the
evidence in the repository and the explanation to give. Run order and speakers are
in the [team run sheet](phase3-demo.md).

| # | Deliverable | Where it is shown |
| --- | --- | --- |
| 1 | Data / model drift: induce the drift, show detection and monitoring | `scripts/drift_demo.py`, Grafana, Evidently reports, retraining trigger |
| 2 | Model versioning, and the reason for it | MLflow Model Registry, DVC, GHCR, Git tags, live `/model-info` |
| 3 | Complete dashboard with the whole MLOps pipeline | `scripts/build_pipeline_dashboard.py` (all stages) + Grafana (live service) |
| 4 | Governance in the project, and its justification | [`governance.md`](governance.md), [`model_card.md`](model_card.md), release decision |

---

## 1. Induce drift and show detection and monitoring

**What we induce.** `data/production/batches/batch_shifted.csv` is a deliberately
drifted batch made from the 2021–23 data: only older adults, with BMI and systolic
blood pressure shifted upward (clipped to valid ranges). It is clearly labelled as
synthetic. As a control we send **baseline** traffic: people from the original
2017–18 test set, i.e. the same population the model was trained on.

**Live demo (laptop with Docker, ~3 minutes).**

```bash
docker compose up -d --build --wait          # API + Prometheus + Grafana
# open Grafana http://localhost:3000 -> "Health & Wellness API" (refreshes every 5 s)
python -m scripts.drift_demo                 # baseline traffic, then induced-drift traffic
```

What the audience sees:

1. **Grafana while traffic flows:** requests per minute rise; during the induced
   batch the *average risk score* and the *High* share in *Predictions by risk band*
   move up, because the inputs changed.
2. **Detection on the API's own log:** the script cuts each scenario's requests out
   of `logs/predictions.jsonl` and runs Evidently on the logged inputs.
3. **Decision:** the labelled check runs drift + performance + the retraining trigger.

Result of the 400-row run (offline mode, same procedure):

| Scenario | Features drifted | Prediction drift | ROC-AUC | Recall | Retrain? |
| --- | --- | --- | --- | --- | --- |
| Baseline (same population) | 5/21 (24%) — below the 30% rule | no | 0.855 | 0.805 | **no** |
| **Induced drift** | **16/21 (76%)** — age, SBP, BMI, exercise, pulse most | **yes** | 0.729 | 0.914 | **yes** — data drift and ROC-AUC below 0.80 |

On a sample of 400, a few features cross the 0.10 distance threshold by chance
(baseline 5/21); the dataset-level rule (30%) is what decides. The live numbers
can differ slightly from this table because the API rounds probabilities.

**No Docker?** `python -m scripts.drift_demo --offline` gives the same comparison
from the CSV files, and the saved evidence covers the rest:
`reports/drift/batch_results.json` (full stress batch: 13/21 features + prediction
drift; negative control: 0/21), `reports/drift/live_loop/` (1,298 live requests),
and the Grafana screenshots in `reports/phase3/screenshots/`.

**How monitoring runs continuously.** Every CI build runs the drift + trigger check
on a production batch and attaches the `monitoring-report` artifact (PR #40), so
monitoring is part of the pipeline, not a one-off script.

**What to say.** "Monitoring has two layers. Grafana shows the *service*: traffic,
errors, latency and the distribution of risk scores, live. Evidently checks the
*data*: are today's inputs still like the training data? When we induce drift, both
react — the score distribution moves on the dashboard, 16 of 21 inputs drift, and the
trigger requests retraining. Same-population traffic does not trigger, so it is not
a false alarm."

---

## 2. Model versioning and why we version

**What is versioned, and where.**

| What | Tool | Version identifiers |
| --- | --- | --- |
| Code, configs, tests | Git / GitHub | commits, tags `data-v1`, `phase2-review`, `phase3-review` |
| Raw and processed data, splits | DVC on DagsHub | `dvc.lock` fingerprints (md5) per stage; tag `data-v1` |
| Training runs | MLflow on DagsHub | run IDs with parameters, metrics, Git commit and data version |
| Models | MLflow Model Registry | `cardiometabolic-risk-model` **v1**, **v2 = `rollback`**, **v3 = `champion`** (released 1 Dec 2026) |
| Served model file | DVC | `models/model.skops` + `models/model_info.json` (version, source run, features, threshold, metrics) |
| Deployable images | GHCR | one Docker image per Git commit |
| Running service | Render + `/model-info` | live model version and the exact deployed commit |

| Registry version | Alias | Source run | Meaning |
| --- | --- | --- | --- |
| v1 | — | `077b7781` | first registration of the Phase 2 Logistic Regression run |
| v2 | `rollback` | `077b7781` | same run, registered with the release metadata; served until 1 Dec 2026, now the rollback version |
| v3 | `champion` (also still `challenger`) | `893b1b05` | retrained in Phase 3 on original + later data; first review kept v2 (28 Nov); released and served since 1 Dec 2026 |

**Show it.** DagsHub → Models → `cardiometabolic-risk-model` (three versions, the two
aliases); the live `https://health-wellness-api.onrender.com/model-info`
(`model_version: 3`, `source_run_id`, `service_git_commit`); the registry table on the
pipeline dashboard (`--registry`).

**Why we version (the justification).**

1. **Traceability** — any prediction can be traced to the model version, the training
   run, the data version and the code commit. `/model-info` answers "what is running?"
2. **Reproducibility** — `git checkout <tag>` + `dvc pull` + `dvc repro` rebuilds the
   same data and model; CI fails if `dvc.lock` would change.
3. **Safe comparison** — champion and challenger exist side by side, so v3 could be
   evaluated on the same holdouts without touching production.
4. **Rollback** — every release is a commit-tagged image; we rehearsed rolling back
   and restoring on 10 November.
5. **Audit and governance** — aliases make the release decision explicit: moving
   `champion` requires a reviewed pull request, never an automatic step.

---

## 3. Complete dashboard with the whole MLOps pipeline

Two dashboards, each for its job:

| Dashboard | Shows | How to open |
| --- | --- | --- |
| **MLOps Pipeline Dashboard** | every stage: data → validation → training → registry → quality gate → CI/CD → deployment → monitoring → degradation → trigger → challenger → governance | **Best for the demo:** `python -m scripts.build_pipeline_dashboard --live --registry --serve` → `http://127.0.0.1:8050` (Refresh rebuilds the data). Or build the file: `python -m scripts.build_pipeline_dashboard --live --registry` → `reports/pipeline_dashboard/index.html`. Also built on every CI run (artifact `mlops-pipeline-dashboard`) |
| **Grafana** | the live service: requests, error rate, latency p50/p95, predictions by band, average score, score heatmap, model version | `docker compose up` → `http://localhost:3000` |

The pipeline dashboard is a monitoring app with a sidebar and ten pages, each built
only from evidence the project produces:

| Page | Shows |
| --- | --- |
| Overview | pipeline status, ROC-AUC, recall, data quality, drift, model version, last training, experiments; stages needing review; recent activity |
| Pipeline | the 12-stage flow, stage cards with evidence links (filter by status), the DVC stages from `dvc.yaml` |
| Data quality | checks per table, missing values per column, training vs production missingness, check types, searchable feature-level checks |
| Model performance | six metrics, confusion matrix, class balance, 7-model comparison (sortable), recall by group, ROC and calibration curves |
| Drift monitoring | trend over production batches, feature × dataset drift heatmap, input distances, degradation, alerts and trigger decisions, drift demo, Grafana snapshot |
| Experiments | MLflow runs with parameters, durations and train vs test ROC-AUC; the retraining run |
| Model registry | v1 / v2 rollback / v3 champion, v2 vs v3 on both holdouts, promotion checklist and the release decisions |
| CI/CD | workflow jobs, recent GitHub Actions runs with durations, live deployment |
| Reports, Settings | evidence files and local Evidently reports; theme and data-source details |

With `--live` it calls the live API and the GitHub Actions API; with `--registry` it
reads model versions and runs from MLflow. Missing evidence is shown as an empty
state, never as an invented number.

**What to say.** "This page is the whole pipeline on one screen. Each card reads the
real report from the repository — validation, comparison, quality gate, registry,
CI/CD, the live API, drift, the trigger and the governance decision. Amber cards are
not errors: they are the warnings we report by design, such as the young-adult recall
and the drift we detected. Grafana is the second view, for the live service."

---

## 4. Governance — what we do and why

**What governance is in place** (details in [`governance.md`](governance.md)):

| Control | How it works here |
| --- | --- |
| Owners and decision rights | each area has a named owner; authors never approve their own PR |
| Change control | protected `main`: PR + one approval + required CI checks; thresholds change only by a reviewed decision |
| Quality gate | hard rules (ROC-AUC ≥ 0.80, recall ≥ 0.75, +0.20 over Dummy, no leakage) block weaker models |
| Human release approval | the trigger and promotion rule only make a model *eligible*; promotion needs a team decision in a reviewed PR |
| Recorded decisions | 28 Nov 2026: keep v2 (approved by all four). 1 Dec 2026: v3 released through PR #60, v2 kept for rollback — approved by all four members on 1 December 2026 (reason in governance.md) |
| Fairness and explainability | subgroup recall (Fairlearn) and SHAP on every candidate; weaknesses kept in issue #25 |
| Privacy | no names or IDs in logs; request logs never contain health inputs; production would add access control and retention |
| Audit trail | Git history, MLflow runs, DVC fingerprints, CI runs and artifacts, commit-tagged images |
| Incident response and rollback | rehearsed rollback to a previous image; CD verifies the live commit |
| Model card | intended use, limits, results on both datasets, subgroup performance, decision |

**Why this level of governance is justified.**

1. **Health data and health advice.** Wrong outputs can falsely reassure someone at
   risk, so model changes must be deliberate, reviewed and reversible.
2. **Automation can be wrong.** The trigger fired on every ordinary batch; an
   automatic retrain-and-deploy loop would have replaced the model unnecessarily.
   Human approval caught that the challenger loses ~2 points of recall on the
   original population.
3. **Fairness.** Overall metrics hid that young adults are detected poorly (1/14 → 3/14).
   Subgroup checks and an open issue keep this visible instead of averaged away.
4. **Accountability.** Named approvers, dates and evidence files mean every decision
   can be explained later — the core idea of model governance.
5. **Proportionate.** This is an awareness tool, not a diagnostic device, so we use
   lightweight controls (PR reviews, recorded decisions, a model card) rather than
   clinical certification — and we state clearly that it is not clinically validated.
