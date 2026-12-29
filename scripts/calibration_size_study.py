"""比较不同校准集规模对温度缩放的影响。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bsce_gra.calibration import TemperatureScaler
from bsce_gra.metrics import calibration_metrics, classification_metrics

FRACTIONS = (0.25, 0.5, 1.0)
_ABLATION = re.compile(r"_a\d+b\d+$")


def study_run(run_dir: Path, rng: np.random.Generator) -> list[dict[str, object]]:
    """Fit T on several calibration-subset sizes and score the test split once."""
    data = np.load(run_dir / "predictions.npz")
    test_logits, test_labels = data["test_logits"], data["test_labels"]
    cal_logits, cal_labels = data["cal_logits"], data["cal_labels"]
    order = rng.permutation(len(cal_labels))
    rows: list[dict[str, object]] = []
    for fraction in FRACTIONS:
        take = max(8, int(round(fraction * len(order))))
        index = order[:take]
        scaler = TemperatureScaler().fit(cal_logits[index], cal_labels[index])
        scaled = scaler.transform(test_logits)
        cal = calibration_metrics(scaled, test_labels)
        task = classification_metrics(scaled, test_labels)
        rows.append(
            {
                "cal_fraction": fraction,
                "n_calibration": take,
                "temperature": scaler.temperature,
                "ece": cal["ece"],
                "nll": task["nll"],
                "brier": task["brier"],
                "accuracy": task["accuracy"],
            }
        )
    return rows


def main() -> int:
    """Run the study over every main-grid run."""
    parser = argparse.ArgumentParser(
        description="Temperature scaling vs calibration size"
    )
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--out", default="results/tables/temperature_size.csv")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    records: list[dict[str, object]] = []
    for run_dir in sorted(raw_dir.iterdir()):
        metrics_path = run_dir / "metrics.json"
        predictions = run_dir / "predictions.npz"
        if not (metrics_path.exists() and predictions.exists()):
            continue
        import json

        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if payload["experiment"].startswith(("pneumonia_resnet", "derma_resnet")):
            continue
        if isinstance(_ABLATION.search(payload["experiment"]), re.Match):
            # exponent-ablation configs (…_a{alpha}b{beta}) must not enter this study:
            # they share the loss name and would be merged into the main setting.
            continue
        rng = np.random.default_rng(payload["seed"])
        for row in study_run(run_dir, rng):
            row.update(
                {
                    "run_id": payload["run_id"],
                    "dataset": payload["dataset"],
                    "loss": payload["loss"],
                    "seed": payload["seed"],
                }
            )
            records.append(row)

    frame = pd.DataFrame(records)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = (
        frame.groupby(["dataset", "loss", "cal_fraction"])
        .agg(
            temperature=("temperature", "mean"),
            ece=("ece", "mean"),
            ece_std=("ece", "std"),
            nll=("nll", "mean"),
        )
        .reset_index()
    )
    summary_path = out.with_name("temperature_size_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
