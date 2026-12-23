"""Pick each run's checkpoint on the select episodes and write weights/<arm>_s<seed>.pt."""

from __future__ import annotations

import argparse
from pathlib import Path

from ila import rld_adapter
from ila.train.select import select_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="run names under runs_root, e.g. bc bc_dagger")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--runs-root", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument("--weights", type=Path, default=None, help="default: configs/paths.yaml")
    args = parser.parse_args()

    paths = rld_adapter.load_paths()
    for arm in args.arms:
        for seed in args.seeds:
            select_run(
                (args.runs_root or paths["runs_root"]) / arm / f"s{seed}",
                (args.weights or paths["weights"]) / f"{arm}_s{seed}.pt",
                workers=args.workers,
            )


if __name__ == "__main__":
    main()
