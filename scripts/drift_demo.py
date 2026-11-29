"""Induce data drift on purpose and show that monitoring detects it.

Scenario 1 — baseline: people from the original 2017–18 test set (same population
as the training data). Expected: little or no drift, no retraining.
Scenario 2 — induced drift: the synthetic stress batch (older ages, higher BMI and
systolic blood pressure, clipped to valid ranges). Expected: strong input and
prediction drift, and the retraining trigger fires.

Modes
  live (default)  replay each scenario through the running API (docker compose up),
                  cut that scenario's requests out of the API's own prediction log,
                  and run Evidently on the logged inputs. Grafana shows the change live.
  --offline       run the same comparison directly on the CSV files (no Docker needed).

Both modes then run the labelled check (drift + performance + trigger) on each scenario.

    python -m scripts.drift_demo                 # live, needs the Compose stack
    python -m scripts.drift_demo --offline       # laptop without Docker

Outputs: reports/drift/demo/<scenario>/ (Evidently HTML + JSON summaries; git-ignored).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from scripts import monitor_batch
from scripts.simulate_traffic import replay_batch
from src.monitoring import drift

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {
    "baseline": ROOT / "data/processed/test.csv",
    "induced_drift": ROOT / "data/production/batches/batch_shifted.csv",
}


def count_lines(path: Path) -> int:
    try:
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except FileNotFoundError:
        return 0


def new_log_lines(path: Path, start: int, expected: int, wait: float = 15.0) -> list[str]:
    """Lines appended to the prediction log after `start`, waiting briefly for the last writes."""
    deadline = time.monotonic() + wait
    while count_lines(path) < start + expected and time.monotonic() < deadline:
        time.sleep(0.5)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[start:]


def run_scenario(name: str, source: Path, out: Path, *, limit: int, live: bool, api_url: str,
                 log_path: Path, rate: float) -> dict:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(source).head(limit)
    labelled = folder / f"{name}.csv"
    sample.to_csv(labelled, index=False, lineterminator="\n")

    if live:
        before = count_lines(log_path)
        traffic = replay_batch(sample, api_url, rate=rate)
        if traffic["network_errors"] or traffic["other"]:
            raise SystemExit(f"{name}: API errors during replay {traffic} — is `docker compose up` running?")
        lines = new_log_lines(log_path, before, traffic["200"])
        if len(lines) < traffic["200"]:
            raise SystemExit(f"{name}: only {len(lines)} of {traffic['200']} predictions reached {log_path}")
        current = folder / f"{name}_api_log.jsonl"
        current.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    else:
        traffic, current = None, labelled

    drift.main(["--current", str(current), "--out", str(folder)])
    drift_summary = json.loads((folder / "drift_summary.json").read_text(encoding="utf-8"))
    labelled_out = folder / "labelled_check"
    monitor_batch.main(["--current", str(labelled), "--out", str(labelled_out)])
    trigger = json.loads((labelled_out / "trigger.json").read_text(encoding="utf-8"))
    performance = json.loads((labelled_out / "performance.json").read_text(encoding="utf-8"))
    return {"scenario": name, "rows": len(sample), "traffic": traffic,
            "monitored_input": "API prediction log" if live else "CSV file",
            "drifted_features": len(drift_summary["drifted_features"]),
            "share_drifted": round(drift_summary["share_drifted_features"], 3),
            "dataset_drift": drift_summary["dataset_drift"], "prediction_drift": drift_summary["prediction_drift"],
            "top_drifted": sorted(drift_summary["drifted_features"],
                                  key=lambda f: -drift_summary["distances"][f])[:5],
            "roc_auc": round(performance["roc_auc"], 3), "recall": round(performance["recall"], 3),
            "retrain_needed": trigger["retrain_needed"], "reasons": trigger["reasons"],
            "report": str(next(folder.glob("*_drift.html"), ""))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use the CSV files directly (no running API)")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--log", type=Path, default=ROOT / "logs/predictions.jsonl",
                        help="prediction log written by the API (Compose mounts ./logs)")
    parser.add_argument("--limit", type=int, default=400, help="rows sent per scenario")
    parser.add_argument("--rate", type=float, default=20, help="requests per second in live mode")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/drift/demo")
    args = parser.parse_args(argv)
    if args.limit < 50:
        parser.error("--limit must be at least 50 rows for a meaningful drift estimate")

    results = [run_scenario(name, source, args.out, limit=args.limit, live=not args.offline,
                            api_url=args.api_url, log_path=args.log, rate=args.rate)
               for name, source in SCENARIOS.items()]
    (args.out / "demo_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\nScenario        Features drifted  Prediction drift  ROC-AUC  Recall  Retrain?  Reasons")
    for r in results:
        print(f"{r['scenario']:<15} {r['drifted_features']:>2}/21 ({r['share_drifted']:.0%})"
              f"      {'yes' if r['prediction_drift'] else 'no':<16}  {r['roc_auc']:.3f}    {r['recall']:.3f}  "
              f"{'YES' if r['retrain_needed'] else 'no':<8}  {', '.join(r['reasons']) or '-'}")
    print(f"\nMost drifted (induced): {', '.join(results[1]['top_drifted'])}")
    print(f"Evidently reports: {results[0]['report']}\n                   {results[1]['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
