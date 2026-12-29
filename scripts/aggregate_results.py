"""汇总脚本：生成 results/tables 下的表格。"""

from __future__ import annotations

import argparse
import json
import sys

from bsce_gra.aggregate import aggregate


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Aggregate run metrics")
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--out-dir", default="results/tables")
    args = parser.parse_args()
    payload = aggregate(args.raw_dir, args.out_dir)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
