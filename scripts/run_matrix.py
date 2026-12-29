"""批量运行 configs/matrix.yaml 中的实验。"""

from __future__ import annotations

import argparse
import sys

from bsce_gra.cli import main


def build_parser() -> argparse.ArgumentParser:
    """Argument parser mirroring the CLI subcommand."""
    parser = argparse.ArgumentParser(description="Run the experiment matrix")
    parser.add_argument("--matrix", default="configs/matrix.yaml")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    argv = ["matrix", "--matrix", args.matrix, "--jobs", str(args.jobs)]
    if args.resume:
        argv.append("--resume")
    sys.exit(main(argv))
