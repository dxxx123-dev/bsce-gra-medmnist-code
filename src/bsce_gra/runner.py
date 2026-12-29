"""用子进程批量运行实验矩阵。"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bsce_gra.utils import get_logger, read_json

logger = get_logger(__name__)


@dataclass
class RunSpec:
    """One (config, seed) job of a matrix."""

    config: str
    seed: int
    tag: str

    @property
    def command(self) -> list[str]:
        """Command executed for this job."""
        return [
            sys.executable,
            "-m",
            "bsce_gra.cli",
            "run",
            "--config",
            self.config,
            "--seed",
            str(self.seed),
        ]


def load_matrix(path: Path) -> dict[str, Any]:
    """Read a matrix YAML file."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "experiments" not in payload:
        raise ValueError(f"Matrix {path} must contain an 'experiments' list")
    return payload


def expand_matrix(payload: dict[str, Any]) -> list[RunSpec]:
    """Turn ``experiments`` entries into individual runs."""
    specs: list[RunSpec] = []
    for entry in payload["experiments"]:
        config = str(entry["config"])
        tag = str(entry.get("tag", Path(config).stem))
        for seed in entry["seeds"]:
            specs.append(RunSpec(config=config, seed=int(seed), tag=tag))
    return specs


def _run_id_of(spec: RunSpec) -> str:
    """Read the experiment name from the config without importing torch."""
    payload = yaml.safe_load(Path(spec.config).read_text(encoding="utf-8"))
    return f"{payload['name']}_seed{spec.seed}"


def execute_matrix(
    matrix_path: Path, jobs: int = 1, skip_existing: bool = False
) -> dict[str, Any]:
    """Execute every run of a matrix, at most ``jobs`` at a time."""
    payload = load_matrix(matrix_path)
    specs = expand_matrix(payload)
    output_dir = Path(payload.get("output_dir", "results/raw"))
    log_dir = Path(payload.get("log_dir", "results/logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        spec
        for spec in specs
        if not (
            skip_existing and (output_dir / _run_id_of(spec) / "metrics.json").exists()
        )
    ]
    logger.info(
        "matrix %s: %d runs, %d pending", matrix_path.name, len(specs), len(pending)
    )

    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(Path.cwd() / "src"))
    threads = int(payload.get("threads_per_job", 0))
    if threads > 0:
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)

    results: list[dict[str, Any]] = []
    running: list[tuple[RunSpec, subprocess.Popen, Any]] = []
    queue = list(pending)
    started = time.perf_counter()

    while queue or running:
        while queue and len(running) < max(jobs, 1):
            spec = queue.pop(0)
            log_path = log_dir / f"{_run_id_of(spec)}.log"
            handle = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                spec.command, stdout=handle, stderr=subprocess.STDOUT, env=env
            )
            running.append((spec, process, handle))
            logger.info("started %s (pid %d)", _run_id_of(spec), process.pid)
        time.sleep(1.0)
        still_running: list[tuple[RunSpec, subprocess.Popen, Any]] = []
        for spec, process, handle in running:
            code = process.poll()
            if code is None:
                still_running.append((spec, process, handle))
                continue
            handle.close()
            run_dir = output_dir / _run_id_of(spec)
            metrics_path = run_dir / "metrics.json"
            record = {
                "run_id": _run_id_of(spec),
                "config": spec.config,
                "seed": spec.seed,
                "returncode": code,
                "metrics_found": metrics_path.exists(),
            }
            if metrics_path.exists():
                metrics = read_json(metrics_path)
                record["accuracy"] = metrics["test"]["accuracy"]
                record["ece"] = metrics["test"]["ece"]
            results.append(record)
            logger.info(
                "finished %s rc=%d acc=%s ece=%s",
                record["run_id"],
                code,
                record.get("accuracy"),
                record.get("ece"),
            )
        running = still_running
        if not running and not queue:
            break

    summary = {
        "matrix": str(matrix_path),
        "total_seconds": time.perf_counter() - started,
        "runs": results,
        "failures": [item["run_id"] for item in results if item["returncode"] != 0],
    }
    out_path = log_dir / f"{matrix_path.stem}_summary.json"
    from bsce_gra.utils import write_json

    write_json(out_path, summary)
    logger.info("matrix finished in %.1fs -> %s", summary["total_seconds"], out_path)
    return summary
