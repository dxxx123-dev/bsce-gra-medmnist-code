"""把逐次实验的 metrics 汇总为表格，并计算配对 bootstrap 区间。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bsce_gra.metrics import softmax
from bsce_gra.selective import selective_report
from bsce_gra.utils import get_logger, read_json, write_json

logger = get_logger(__name__)

METRIC_KEYS = (
    "accuracy",
    "macro_f1",
    "auroc",
    "nll",
    "brier",
    "ece",
    "ece_adaptive",
    "mce",
)
MAIN_EXPERIMENTS = (
    "pneumonia_ce",
    "pneumonia_focal",
    "pneumonia_bsce",
    "pneumonia_bsce_gra",
    "derma_ce",
    "derma_focal",
    "derma_bsce",
    "derma_bsce_gra",
)

SELECTIVE_KEYS = (
    "aurc",
    "augrc",
    "risk@coverage_0.80",
    "risk@coverage_0.90",
    "risk@coverage_1.00",
    "coverage@risk_0.05",
)


def load_runs(raw_dir: Path) -> list[dict[str, Any]]:
    """Read every ``metrics.json`` under ``raw_dir``."""
    runs: list[dict[str, Any]] = []
    for path in sorted(Path(raw_dir).glob("*/metrics.json")):
        payload = read_json(path)
        payload["_path"] = str(path)
        runs.append(payload)
    if not runs:
        raise FileNotFoundError(f"No metrics.json found under {raw_dir}")
    return runs


def runs_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten runs into a tidy dataframe (one row per run)."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        row: dict[str, Any] = {
            "run_id": run["run_id"],
            "experiment": run["experiment"],
            "dataset": run["dataset"],
            "model": run["model"],
            "image_size": run["image_size"],
            "loss": run["loss"],
            "loss_gamma": run["loss_gamma"],
            "loss_norm": run["loss_norm"],
            "seed": run["seed"],
            "parameters": run["parameters"],
            "temperature": run["calibration"]["temperature"],
            "train_seconds": run["efficiency"]["train_seconds"],
            "seconds_per_epoch": run["efficiency"]["seconds_per_epoch"],
            "peak_gpu_memory_mb": run["efficiency"]["peak_gpu_memory_mb"],
            "latency_ms_per_image_b32": run["efficiency"]["latency"]["batch32"][
                "ms_per_image"
            ],
            "latency_ms_per_image_b1": run["efficiency"]["latency"]["batch1"][
                "ms_per_image"
            ],
        }
        for key in METRIC_KEYS:
            row[key] = run["test"][key]
            row[f"{key}_ts"] = run["test_temperature_scaled"][key]
        for key in SELECTIVE_KEYS:
            row[key] = run["selective"][key]
            row[f"{key}_ts"] = run["selective_temperature_scaled"][key]
        row["sensitivity"] = run["test"].get("sensitivity", float("nan"))
        row["specificity"] = run["test"].get("specificity", float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame, group: tuple[str, ...]) -> pd.DataFrame:
    """Mean and standard deviation per group over seeds."""
    metrics = (
        list(METRIC_KEYS) + list(SELECTIVE_KEYS) + [f"{key}_ts" for key in METRIC_KEYS]
    )
    metrics += [
        "temperature",
        "train_seconds",
        "seconds_per_epoch",
        "parameters",
        "latency_ms_per_image_b1",
        "latency_ms_per_image_b32",
        "sensitivity",
        "specificity",
    ]
    grouped = frame.groupby(list(group), dropna=False)[metrics]
    out = grouped.agg(["mean", "std"])
    out.columns = [f"{name}_{stat}" for name, stat in out.columns]
    out = out.reset_index()
    out["n_seeds"] = grouped.size().to_numpy()
    return out


def paired_bootstrap(
    raw_dir: Path,
    seeds: list[int] | None = None,
    n_boot: int = 2000,
    baseline: str = "pneumonia_ce",
    metric: str = "ece",
    rng_seed: int = 20261111,
) -> dict[str, Any]:
    """Paired bootstrap over test samples for ``metric`` differences to a baseline.

    The same resampled test indices are used for the baseline and the compared
    method, which controls the variance of the difference. Intervals are
    percentile intervals over test samples.

    Args:
        raw_dir: Directory with per-run ``predictions.npz`` files.
        seeds: Seeds to include (default: every available run per experiment).
        n_boot: Bootstrap replicates.
        baseline: Experiment name of the reference run (e.g. ``pneumonia_ce``).
        metric: ``ece``, ``aurc`` or ``accuracy``.
        rng_seed: Seed of the bootstrap generator.
    """
    from bsce_gra.metrics import expected_calibration_error

    rng = np.random.default_rng(rng_seed)
    runs: dict[str, dict[int, Path]] = {}
    dataset_of: dict[str, str] = {}
    for path in sorted(Path(raw_dir).glob("*/predictions.npz")):
        payload = read_json(path.parent / "metrics.json")
        if payload["experiment"] not in MAIN_EXPERIMENTS:
            continue
        if seeds is not None and payload["seed"] not in seeds:
            continue
        dataset_of[payload["experiment"]] = payload["dataset"]
        runs.setdefault(payload["experiment"], {})[payload["seed"]] = path

    # Only experiments of the baseline's dataset are comparable: the test split
    # decides the resampling indices.
    target_dataset = dataset_of.get(baseline)
    if target_dataset is None:
        raise ValueError(f"Baseline experiment {baseline!r} not found in {raw_dir}")
    runs = {
        name: per_seed
        for name, per_seed in runs.items()
        if dataset_of[name] == target_dataset
    }

    if baseline not in runs:
        raise ValueError(f"Baseline experiment {baseline!r} not found in {raw_dir}")

    def score(arrays: Any, idx: np.ndarray) -> float:
        logits = arrays["test_logits"][idx]
        labels = arrays["test_labels"][idx]
        if metric == "accuracy":
            return float((logits.argmax(axis=1) == labels).mean())
        if metric == "ece":
            value, _ = expected_calibration_error(softmax(logits), labels)
            return value
        if metric == "aurc":
            probs = softmax(logits)
            return selective_report(probs.max(axis=1), labels, probs.argmax(axis=1))[
                "aurc"
            ]
        raise ValueError(f"Unsupported metric {metric!r}")

    common_seeds = sorted(runs[baseline])
    if not common_seeds:
        raise ValueError("No seed available for the baseline")
    results: dict[str, Any] = {
        "metric": metric,
        "baseline": baseline,
        "comparisons": {},
    }
    base_arrays = {seed: np.load(runs[baseline][seed]) for seed in common_seeds}
    n_test = len(base_arrays[common_seeds[0]]["test_labels"])

    for exp_name, per_seed in runs.items():
        if exp_name == baseline:
            continue
        seeds_here = [seed for seed in common_seeds if seed in per_seed]
        if not seeds_here:
            continue
        arrays = {seed: np.load(per_seed[seed]) for seed in seeds_here}
        deltas = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_test, n_test)
            per_seed_delta = [
                score(arrays[seed], idx) - score(base_arrays[seed], idx)
                for seed in seeds_here
            ]
            deltas.append(float(np.mean(per_seed_delta)))
        deltas_arr = np.asarray(deltas)
        results["comparisons"][exp_name] = {
            "mean_delta": float(deltas_arr.mean()),
            "ci_low": float(np.percentile(deltas_arr, 2.5)),
            "ci_high": float(np.percentile(deltas_arr, 97.5)),
            "prob_gain": float((deltas_arr < 0).mean())
            if metric != "accuracy"
            else float((deltas_arr > 0).mean()),
            "seeds": seeds_here,
        }
    return results


def aggregate(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """写出汇总用的 CSV 和 JSON 表。"""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(raw_dir)
    frame = runs_frame(runs)
    frame.to_csv(out_dir / "runs.csv", index=False)

    summaries: dict[str, Any] = {}
    for dataset in sorted(frame["dataset"].unique()):
        subset = frame[frame["dataset"] == dataset]
        by_loss = summarise(subset, ("dataset", "loss", "loss_gamma", "loss_norm"))
        by_loss.to_csv(out_dir / f"summary_{dataset}.csv", index=False)
        summaries[dataset] = by_loss.to_dict(orient="records")
        main_only = subset[
            (subset["loss"] != "bsce_gra")
            | ((subset["loss_gamma"] == 2.0) & (subset["loss_norm"] == 2.0))
        ]
        summarise(main_only, ("dataset", "loss")).to_csv(
            out_dir / f"main_{dataset}.csv", index=False
        )

    boot: dict[str, Any] = {}
    for metric in ("ece", "aurc", "accuracy"):
        for baseline in ("pneumonia_ce", "pneumonia_bsce", "derma_ce", "derma_bsce"):
            try:
                payload = paired_bootstrap(raw_dir, metric=metric, baseline=baseline)
            except (ValueError, FileNotFoundError) as exc:
                logger.warning("bootstrap %s/%s skipped: %s", metric, baseline, exc)
                continue
            boot.setdefault(metric, {})[baseline] = payload
    write_json(out_dir / "bootstrap.json", boot)

    coverage = []
    for payload in runs:
        coverage.append(
            {
                "run_id": payload["run_id"],
                "experiment": payload["experiment"],
                "dataset": payload["dataset"],
                "loss": payload["loss"],
                "seed": payload["seed"],
                "ece": payload["test"]["ece"],
                "aurc": payload["selective"]["aurc"],
                "augrc": payload["selective"]["augrc"],
                "risk@0.90": payload["selective"]["risk@coverage_0.90"],
                "coverage@risk0.05": payload["selective"]["coverage@risk_0.05"],
                "accuracy": payload["test"]["accuracy"],
            }
        )
    pd.DataFrame(coverage).to_csv(out_dir / "selective_summary.csv", index=False)
    logger.info("wrote tables to %s", out_dir)
    return {"n_runs": len(runs), "out_dir": str(out_dir), "datasets": list(summaries)}
