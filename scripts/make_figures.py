"""Thin wrapper: render every report figure.

Usage:
    python scripts/make_figures.py --raw-dir results/raw --out-dir results/figures
"""

from __future__ import annotations

import argparse
import json
import sys

from bsce_gra.figures import make_figures


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Render report figures")
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()
    payload = make_figures(args.raw_dir, args.out_dir)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
