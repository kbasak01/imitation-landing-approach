"""Rebuild results/tables from results/episodes.parquet, or from freshly flown rows."""

from __future__ import annotations

import argparse
from pathlib import Path

from ila.eval import tables
from ila.eval.matrix import load_jobs
from ila.rld_adapter import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=Path,
        default=None,
        help="output folder of evaluate.py, complete; replaces the shipped flights",
    )
    parser.add_argument("--episodes", type=Path, default=REPO_ROOT / "results" / "episodes.parquet")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    ep = tables.Episodes.read(args.episodes)
    if args.rows is not None:
        jobs = load_jobs()
        flown_here = {job.tag for job in jobs}
        others = [r for r in ep.table.to_pylist() if r["tag"] not in flown_here]
        records = [
            record
            for job in jobs
            for record in tables.episode_records(job, args.rows / job.rel_path)
        ]
        args.out.mkdir(parents=True, exist_ok=True)
        tables.write_episodes([*records, *others], args.out / "episodes.parquet")
        ep = tables.Episodes.read(args.out / "episodes.parquet")

    success = tables.success_table(ep)
    tables.write_csv(success, args.out / "tables" / "success.csv")
    contrasts = tables.contrast_table(ep)
    tables.write_csv(contrasts, args.out / "tables" / "contrasts.csv")
    markdown = tables.id_table(success)
    (args.out / "tables" / "success_id.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    for c in contrasts:
        print(f"{c['contrast']} ({c['ss']}): {c['estimate']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]")


if __name__ == "__main__":
    main()
