"""命令行入口：训练、评估、批量实验和结果汇总。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import torch

from bsce_gra.config import ExperimentConfig
from bsce_gra.data import build_datasets, dataset_statistics
from bsce_gra.evaluate import compare_detach_effect, evaluate_run
from bsce_gra.losses import build_loss
from bsce_gra.models import build_model
from bsce_gra.train import Trainer
from bsce_gra.utils import get_device, get_logger, seed_everything, write_json

logger = get_logger(__name__)


def _apply_overrides(
    cfg: ExperimentConfig, args: argparse.Namespace
) -> ExperimentConfig:
    """Apply CLI overrides that never appear in committed config files."""
    cfg = copy.deepcopy(cfg)
    if getattr(args, "seed", None) is not None:
        cfg.seed = int(args.seed)
    if getattr(args, "epochs", None) is not None:
        cfg.optim.epochs = int(args.epochs)
    if getattr(args, "data_size", None) is not None:
        cfg.data.size = int(args.data_size)
    if getattr(args, "batch_size", None) is not None:
        cfg.data.batch_size = int(args.batch_size)
    if getattr(args, "output_dir", None) is not None:
        cfg.output_dir = str(args.output_dir)
    if getattr(args, "name_suffix", None):
        cfg.name = f"{cfg.name}_{args.name_suffix}"
    if getattr(args, "threads", None) is not None:
        torch.set_num_threads(int(args.threads))
    cfg.validate()
    return cfg


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    """Train one configured run and return its timing summary."""
    cfg = _apply_overrides(ExperimentConfig.from_yaml(args.config), args)
    seed_everything(cfg.seed)
    device = get_device(prefer_cuda=not args.cpu)
    bundle = build_datasets(cfg.data, cfg.seed)
    model = build_model(cfg.model, bundle.n_channels, bundle.n_classes)
    loss_fn = build_loss(cfg.loss)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.run_dir / "config.yaml")
    write_json(cfg.run_dir / "data_stats.json", dataset_statistics(bundle))
    if args.record_detach_check:
        write_json(
            cfg.run_dir / "gradient_check.json",
            compare_detach_effect(cfg, device),
        )
    trainer = Trainer(cfg, model, bundle, loss_fn, device, cfg.run_dir)
    summary = trainer.fit()
    logger.info("finished %s in %.1fs", cfg.run_id, summary["train_seconds"])
    return summary


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate one trained run on the test split."""
    cfg = _apply_overrides(ExperimentConfig.from_yaml(args.config), args)
    seed_everything(cfg.seed)
    device = get_device(prefer_cuda=not args.cpu)
    return evaluate_run(cfg, device, n_bins=args.bins)


def cmd_run(args: argparse.Namespace) -> dict[str, Any]:
    """Train and immediately evaluate one run."""
    cmd_train(args)
    return cmd_evaluate(args)


def cmd_matrix(args: argparse.Namespace) -> dict[str, Any]:
    """Sequentially execute every configuration listed in a matrix file."""
    from bsce_gra.runner import execute_matrix

    return execute_matrix(Path(args.matrix), jobs=args.jobs, skip_existing=args.resume)


def cmd_aggregate(args: argparse.Namespace) -> dict[str, Any]:
    """Aggregate raw runs into tables and check completeness."""
    from bsce_gra.aggregate import aggregate

    return aggregate(Path(args.raw_dir), Path(args.out_dir))


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="bsce-gra", description="BSCE-GRA reproduction on MedMNIST"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", required=True, help="Path to a YAML config")
        sp.add_argument("--seed", type=int, default=None, help="Override the seed")
        sp.add_argument("--epochs", type=int, default=None, help="Override epochs")
        sp.add_argument("--data-size", type=int, default=None, help="28/64/128 pixels")
        sp.add_argument("--batch-size", type=int, default=None)
        sp.add_argument("--output-dir", default=None)
        sp.add_argument("--name-suffix", default=None)
        sp.add_argument("--threads", type=int, default=None, help="Torch CPU threads")
        sp.add_argument("--cpu", action="store_true", help="Force CPU execution")

    train_parser = sub.add_parser("train", help="Train one run")
    add_common(train_parser)
    train_parser.add_argument(
        "--record-detach-check",
        action="store_true",
        help="Also record the GRA vs loss-weighting gradient comparison",
    )
    train_parser.set_defaults(func=cmd_train)

    eval_parser = sub.add_parser("evaluate", help="Evaluate one run")
    add_common(eval_parser)
    eval_parser.add_argument("--bins", type=int, default=15, help="ECE bins")
    eval_parser.set_defaults(func=cmd_evaluate)

    run_parser = sub.add_parser("run", help="Train then evaluate")
    add_common(run_parser)
    run_parser.add_argument("--bins", type=int, default=15)
    run_parser.add_argument("--record-detach-check", action="store_true")
    run_parser.set_defaults(func=cmd_run)

    matrix_parser = sub.add_parser("matrix", help="Run a whole experiment matrix")
    matrix_parser.add_argument("--matrix", required=True)
    matrix_parser.add_argument("--jobs", type=int, default=1)
    matrix_parser.add_argument("--resume", action="store_true")
    matrix_parser.set_defaults(func=cmd_matrix)

    agg_parser = sub.add_parser("aggregate", help="Build result tables")
    agg_parser.add_argument("--raw-dir", default="results/raw")
    agg_parser.add_argument("--out-dir", default="results/tables")
    agg_parser.set_defaults(func=cmd_aggregate)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = args.func(args)
    except Exception:  # noqa: BLE001 - CLI boundary: report and fail loudly
        logger.error("command %s failed\n%s", args.command, traceback.format_exc())
        return 1
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
