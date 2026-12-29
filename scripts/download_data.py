"""下载并检查项目用到的 MedMNIST 数据。"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from medmnist import INFO, DermaMNIST, PneumoniaMNIST

AVAILABLE = {"pneumoniamnist": PneumoniaMNIST, "dermamnist": DermaMNIST}


def file_digest(path: Path) -> str:
    """SHA-256 of a file, used as an integrity record for the data card."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """下载指定子集并输出校验值。"""
    parser = argparse.ArgumentParser(description="Download MedMNIST subsets")
    parser.add_argument("--subset", nargs="+", default=["pneumoniamnist", "dermamnist"])
    parser.add_argument("--size", type=int, default=28, choices=(28, 64, 128))
    parser.add_argument("--root", default="data/medmnist")
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for name in args.subset:
        if name not in AVAILABLE:
            print(f"unsupported subset {name}", file=sys.stderr)
            return 1
        cls = AVAILABLE[name]
        for split in ("train", "val", "test"):
            dataset = cls(
                split=split, download=True, as_rgb=True, size=args.size, root=str(root)
            )
            print(
                f"{name} {split}: n={len(dataset)} classes={len(INFO[name]['label'])}"
            )
        npz = root / f"{name}_{args.size}.npz"
        if npz.exists():
            print(f"{npz.name}: sha256={file_digest(npz)[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
