"""AIF360 group-fairness metrics for the champion and challenger on both holdouts.

Complements the Fairlearn subgroup tables (src/monitoring/fairness.py) with the
standard AI Fairness 360 measures reviewers expect: disparate impact,
statistical parity difference, equal opportunity difference, average odds
difference and false negative rate difference.

The favourable outcome is being flagged at risk (label 1): a flag leads to
screening advice, so missing at-risk people in a group is the harm we track.
Comparisons are binary, as AIF360 requires:
  * sex: women (2) compared with men (1);
  * age: adults aged 20-39 compared with adults aged 40+ (issue #25).

The 0.8-1.25 and +/-0.10 ranges are common conventions shown for reading the
numbers. They are NOT project release gates; changing gates needs a recorded
team decision (docs/governance.md).

Usage:
  python -m src.monitoring.aif360_metrics                      # champion + local challenger
  python -m src.monitoring.aif360_metrics --challenger-registry-version 3
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd

from src.api.predictor import Predictor

ROOT = Path(__file__).resolve().parents[2]
HOLDOUTS = {"2017": ROOT / "data/processed/test.csv", "2021": ROOT / "data/production/test_2021.csv"}
HOLDOUT_LABELS = {"2017": "2017–18 original holdout", "2021": "2021–23 later holdout"}
LABEL = "cardiometabolic"
MODEL_NAME = "cardiometabolic-risk-model"
TRACKING_URI = "https://dagshub.com/Rishi799/health-wellness-mlops.mlflow"

# Each attribute is reduced to a binary indicator: 1 = reference group, 0 = compared group.
ATTRIBUTES = {
    "sex": {"compared": "Women", "reference": "Men", "reference_rule": lambda f: (f["sex"] == 1).astype(int)},
    "age": {"compared": "Age 20–39", "reference": "Age 40+", "reference_rule": lambda f: (f["age"] >= 40).astype(int)},
}
RATIO_RANGE = (0.8, 1.25)
DIFFERENCE_LIMIT = 0.10


def _quiet_import():
    """Import AIF360 without its optional-dependency warnings cluttering the output."""
    logging.getLogger().setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import aif360
        from aif360.datasets import BinaryLabelDataset
        from aif360.metrics import ClassificationMetric
    logging.getLogger().setLevel(logging.WARNING)
    return aif360.__version__, BinaryLabelDataset, ClassificationMetric


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def group_metrics(labels, predictions, reference, compared_name, reference_name):
    """AIF360 ClassificationMetric for one binary attribute.

    labels/predictions are 0/1 arrays; reference is 1 for the reference group, 0 otherwise.
    """
    labels, predictions, reference = (np.asarray(a, dtype=float) for a in (labels, predictions, reference))
    if not (len(labels) == len(predictions) == len(reference)) or not len(labels):
        raise ValueError("labels, predictions and group indicator must be aligned and non-empty")
    for name, values in (("labels", labels), ("predictions", predictions), ("group indicator", reference)):
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f"{name} must be binary 0/1")
    if reference.min() == reference.max():
        raise ValueError("both groups must be present")
    _, BinaryLabelDataset, ClassificationMetric = _quiet_import()
    truth = pd.DataFrame({"group": reference, "label": labels})
    kwargs = {"favorable_label": 1.0, "unfavorable_label": 0.0, "label_names": ["label"],
              "protected_attribute_names": ["group"]}
    true_ds = BinaryLabelDataset(df=truth, **kwargs)
    pred_ds = true_ds.copy(deepcopy=True)
    pred_ds.labels = predictions.reshape(-1, 1)
    metric = ClassificationMetric(true_ds, pred_ds, unprivileged_groups=[{"group": 0.0}], privileged_groups=[{"group": 1.0}])

    def side(privileged):
        positives = int(metric.num_positives(privileged=privileged))
        return {"n": int(metric.num_instances(privileged=privileged)), "positives": positives,
                "base_rate": _finite(metric.base_rate(privileged=privileged)),
                "selection_rate": _finite(metric.selection_rate(privileged=privileged)),
                "true_positive_rate": _finite(metric.true_positive_rate(privileged=privileged)) if positives else None,
                "false_positive_rate": _finite(metric.false_positive_rate(privileged=privileged))}

    compared, ref = side(False), side(True)
    both_have_positives = compared["positives"] > 0 and ref["positives"] > 0
    di = metric.disparate_impact() if ref["selection_rate"] else float("nan")
    values = {
        "disparate_impact": _finite(di),
        "statistical_parity_difference": _finite(metric.statistical_parity_difference()),
        "equal_opportunity_difference": _finite(metric.equal_opportunity_difference()) if both_have_positives else None,
        "average_odds_difference": _finite(metric.average_odds_difference()) if both_have_positives else None,
        "false_negative_rate_difference": _finite(metric.false_negative_rate_difference()) if both_have_positives else None,
    }
    outside = []
    if values["disparate_impact"] is not None and not RATIO_RANGE[0] <= values["disparate_impact"] <= RATIO_RANGE[1]:
        outside.append("disparate_impact")
    outside += [k for k in ("statistical_parity_difference", "equal_opportunity_difference", "average_odds_difference",
                            "false_negative_rate_difference") if values[k] is not None and abs(values[k]) > DIFFERENCE_LIMIT]
    return {"compared_group": compared_name, "reference_group": reference_name,
            "compared": compared, "reference": ref, "metrics": values,
            "outside_reference_range": outside,
            "base_rate_ratio": _finite(compared["base_rate"] / ref["base_rate"]) if ref["base_rate"] else None}


def assess(predictor, frame, threshold=None):
    threshold = predictor.model_info.get("decision_threshold", 0.5) if threshold is None else threshold
    if LABEL not in frame or not frame["sex"].isin([1, 2]).all() or frame["age"].lt(20).any():
        raise ValueError("holdout must carry the label and follow the adult serving contract")
    probabilities = predictor.model.predict_proba(frame[predictor.features])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    labels = frame[LABEL].astype(int).to_numpy()
    result = {"n": int(len(frame)), "threshold": threshold,
              "overall_theil_index": None, "attributes": {}}
    for name, spec in ATTRIBUTES.items():
        result["attributes"][name] = group_metrics(labels, predictions, spec["reference_rule"](frame),
                                                   spec["compared"], spec["reference"])
    _, BinaryLabelDataset, ClassificationMetric = _quiet_import()
    # Theil index is a whole-population individual-fairness measure (0 = equal benefit).
    truth = pd.DataFrame({"group": ATTRIBUTES["sex"]["reference_rule"](frame).to_numpy(), "label": labels})
    ds = BinaryLabelDataset(df=truth, favorable_label=1, unfavorable_label=0, label_names=["label"],
                            protected_attribute_names=["group"])
    pred = ds.copy(deepcopy=True)
    pred.labels = predictions.reshape(-1, 1).astype(float)
    result["overall_theil_index"] = _finite(ClassificationMetric(ds, pred, [{"group": 0}], [{"group": 1}]).theil_index())
    return result


def registry_challenger(version: str, champion_info: Path, workdir: Path) -> Predictor:
    """Download a registered model version from DagsHub MLflow and load it with the approved skops whitelist."""
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    model_version = mlflow.MlflowClient().get_model_version(MODEL_NAME, version)
    local = Path(mlflow.artifacts.download_artifacts(model_version.source, dst_path=str(workdir)))
    info = json.loads(champion_info.read_text(encoding="utf-8"))
    info.update({"model_version": str(version), "source_run_id": model_version.run_id,
                 "registry_source": model_version.source})
    info_path = local / "model_info.json"
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    predictor = Predictor(local / "model.skops", info_path)
    predictor.load()
    return predictor


def _provenance(predictor, data_path):
    out = {"model_version": predictor.model_version, "source_run_id": predictor.model_info.get("source_run_id"),
           "model_sha256": hashlib.sha256(Path(predictor.model_path).read_bytes()).hexdigest(),
           "dataset": data_path.name, "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest()}
    if predictor.model_info.get("registry_source"):
        out["registry_source"] = predictor.model_info["registry_source"]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenger-model", type=Path, default=ROOT / "artifacts/retraining/challenger.skops")
    parser.add_argument("--challenger-info", type=Path, default=ROOT / "artifacts/retraining/model_info.json")
    parser.add_argument("--challenger-registry-version", help="load the challenger from the MLflow registry instead (e.g. 3)")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/fairness/aif360_summary.json")
    args = parser.parse_args(argv)

    aif_version, _, _ = _quiet_import()
    models = {}
    champion = Predictor()
    champion.load()
    models["champion"] = champion
    with tempfile.TemporaryDirectory() as tmp:
        if args.challenger_registry_version:
            models["challenger"] = registry_challenger(args.challenger_registry_version, champion.info_path, Path(tmp))
        elif args.challenger_model.exists():
            challenger = Predictor(args.challenger_model, args.challenger_info)
            challenger.load()
            models["challenger"] = challenger
        else:
            print(f"Challenger not found at {args.challenger_model}; assessing the champion only "
                  "(use --challenger-registry-version 3 to load it from MLflow).")

        results = []
        for role, predictor in models.items():
            for cycle, path in HOLDOUTS.items():
                if not path.exists():
                    raise FileNotFoundError(f"{path} missing; run dvc pull first")
                entry = {"model": role, "holdout": cycle, "holdout_label": HOLDOUT_LABELS[cycle], **_provenance(predictor, path)}
                entry.update(assess(predictor, pd.read_csv(path)))
                results.append(entry)

    report = {"tool": "AIF360", "aif360_version": aif_version, "date": datetime.now(timezone.utc).isoformat(),
              "favorable_label": "flagged at risk (1)",
              "comparisons": {k: f'{v["compared"]} vs {v["reference"]} (reference)' for k, v in ATTRIBUTES.items()},
              "reading_guide": {"disparate_impact": "compared selection rate / reference selection rate; 1 = parity; common range 0.8-1.25",
                                "statistical_parity_difference": "compared minus reference selection rate; 0 = parity",
                                "equal_opportunity_difference": "compared minus reference recall (true positive rate); 0 = parity",
                                "average_odds_difference": "mean of the TPR and FPR differences; 0 = parity",
                                "false_negative_rate_difference": "compared minus reference miss rate; 0 = parity",
                                "theil_index": "inequality of individual benefit across everyone; 0 = equal",
                                "note": "Ranges are common conventions for reading the numbers, not project release gates. "
                                        "Selection-rate measures also reflect true differences in base rates between groups."},
              "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"AIF360 metrics for {len(results)} model/holdout pairs saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
