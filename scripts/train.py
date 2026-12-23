"""Train one arm and seed, or resume an interrupted run."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ila import rld_adapter
from ila.train.config import TrainConfig
from ila.train.loop import RunSpec, checkpoint_path, train_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="configs/train/<arm>.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="bc_dart only: another noise level, trained as bc_dart_sigma<S>",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument("--runs-root", type=Path, default=None, help="default: configs/paths.yaml")
    parser.add_argument("--rollout-workers", type=int, default=24, help="bc_dagger: CPU processes")
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (quick test)")
    args = parser.parse_args()

    paths = rld_adapter.load_paths()
    runs_root = args.runs_root or paths["runs_root"]
    cfg = TrainConfig.load(args.config, sigma=args.sigma)
    name = cfg.arm if args.sigma is None else f"{cfg.arm}_sigma{args.sigma:.2f}"
    init_from = None
    if cfg.iterations is not None:
        bc_steps = TrainConfig.load(rld_adapter.REPO_ROOT / "configs/train/bc.yaml").steps
        init_from = checkpoint_path(runs_root / "bc" / f"s{args.seed}", 0, bc_steps)
        if not init_from.is_file():
            parser.error(f"train bc seed {args.seed} first: {cfg.arm} starts from {init_from}")
    spec = RunSpec(
        cfg=cfg,
        run_seed=args.seed,
        run_dir=runs_root / name / f"s{args.seed}",
        data_root=args.data_root or paths["data_root"],
        device=args.device,
        init_from=init_from,
        rollout_workers=args.rollout_workers,
        max_steps=args.max_steps,
    )
    train_run(spec)


if __name__ == "__main__":
    main()
