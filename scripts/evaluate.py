"""Fly the evaluation matrix with the weights in weights/; finished jobs are skipped."""

from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

from ila import rld_adapter
from ila.eval import runner
from ila.eval.matrix import load_jobs
from ila.train.select import flight_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tags",
        nargs="+",
        default=["core"],
        choices=["core", "ablation", "dp_Ta", "dp_K", "appearance_shift", "latency"],
    )
    parser.add_argument("--arms", nargs="+", default=None, help="default: every arm of the tags")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--lists", nargs="+", default=None, help="e.g. id unseen_heading")
    parser.add_argument("--limit", type=int, default=None, help="first N episodes of each job")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--weights", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument("--out", type=Path, default=rld_adapter.REPO_ROOT / "artifacts" / "eval")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and exit")
    args = parser.parse_args()

    weights = args.weights or rld_adapter.load_paths()["weights"]
    jobs = [
        j
        for j in load_jobs()
        if j.tag in args.tags
        and (args.arms is None or j.arm in args.arms)
        and (args.seeds is None or j.seed in args.seeds)
        and (args.lists is None or j.list_name in args.lists)
    ]
    for i, job in enumerate(jobs, start=1):
        path = args.out / job.rel_path
        label = f"[{i}/{len(jobs)}] {job.tag} {job.rel_path}"
        if args.dry_run or path.is_file():
            print(label if args.dry_run else f"{label}: done before")
            continue
        start = time.perf_counter()
        task = flight_task(
            weights / f"{job.arm}_s{job.seed}.pt",
            job.episodes()[: args.limit],
            inference=job.inference,
            appearance_shift=job.appearance_shift,
            delay=job.delay,
        )
        rows = runner.run_task(task, workers=args.workers)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(runner.rows_csv(rows))
        success = sum(r["outcome"] == "success" for r in rows)
        print(f"{label}: {success}/{len(rows)}, {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
