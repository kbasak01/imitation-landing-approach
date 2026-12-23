"""Fly one evaluation episode with several policies and write a side-by-side GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

from ila import rld_adapter
from ila.eval import runner
from ila.train.select import flight_task
from ila.viz import gif


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", default=["teacher", "bc", "bc_dagger", "dp"])
    parser.add_argument("--seed", type=int, default=0, help="training seed of the students")
    parser.add_argument("--list", default="id")
    parser.add_argument("--ss", default="SS5")
    parser.add_argument("--index", type=int, default=0, help="episode index within the sea state")
    parser.add_argument("--weights", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument("--out", type=Path, default=rld_adapter.REPO_ROOT / "assets" / "demo.gif")
    args = parser.parse_args()

    weights = args.weights or rld_adapter.load_paths()["weights"]
    listed = rld_adapter.read_list(rld_adapter.list_path(args.list))
    episode = [e for e in listed if e.ss == args.ss and e.index == args.index]
    panels = []
    for name in args.policies:
        if name == "teacher":
            task = runner.FlightTask(
                episode,
                rld_adapter.teacher_spec("ppo"),
                rld_adapter.load_eval_configs(),
                runner.RowTags("ppo"),
            )
        else:
            task = flight_task(weights / f"{name}_s{args.seed}.pt", episode)
        panels.append(gif.fly_panel(name, task))
        print(f"{name}: {panels[-1].outcome}", flush=True)
    gif.write_gif(panels, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
