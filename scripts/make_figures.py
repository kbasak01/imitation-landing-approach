"""Draw the README figures from results/tables/success.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

from ila.viz import figures

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = figures.read_success(args.results / "tables" / "success.csv")
    figures.success_by_sea_state(rows, args.out / "success_id.png")
    figures.success_by_action_steps(rows, args.out / "dp_action_steps.png")
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
