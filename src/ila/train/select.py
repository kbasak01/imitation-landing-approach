"""Closed-loop checkpoint selection on the 150 select episodes.

The checkpoint with the most successes wins; ties go to the lower 95th-percentile closing speed of
the touchdowns, then to the earlier step.
"""

from __future__ import annotations

import functools
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from ila import rld_adapter
from ila.data import episodes as data_episodes
from ila.data.collect import load_collections
from ila.deploy.delay import with_delay
from ila.eval import runner
from ila.policies.registry import Student, load_student, read_checkpoint

P95: Final[float] = 0.95


def training_teacher(config: Mapping[str, Any]) -> str:
    """``T_ppo``, ``T_pid`` or ``T_mix``: the teacher of a run's demonstrations."""
    collection = str(config["data"]["collection"])
    return next(c.teacher for k, c in load_collections().items() if k.startswith(collection))


def _build(
    path: str,
    cfgs: rld_adapter.EvalConfigs,
    *,
    delay: int | None = None,
    **inference: Any,
) -> Student | Any:
    """Build a checkpoint's EMA student on the CPU (picklable ``PolicySpec.build``)."""
    del cfgs
    student = load_student(path, **inference)
    return student if delay is None else with_delay(student, delay)


def flight_task(
    path: Path,
    episodes: Sequence[rld_adapter.ListedEpisode],
    *,
    inference: tuple[int, int, bool] | None = None,
    appearance_shift: str | None = None,
    delay: int | None = None,
) -> runner.FlightTask:
    """Describe a flight of a checkpoint: ``inference`` is ``(Ta, K, ensembling)`` for ``dp``."""
    ckpt = read_checkpoint(path)
    arm, seed = str(ckpt["arm"]), int(ckpt["run_seed"])
    options: dict[str, Any] = {}
    if inference is not None:
        keys = ("n_action_steps", "num_inference_steps", "temporal_ensembling")
        options = dict(zip(keys, inference, strict=True))
    build = functools.partial(_build, str(path), delay=delay, **options)
    ta, k, ensemble = (None, None, None) if inference is None else inference
    return runner.FlightTask(
        episodes=episodes,
        spec=rld_adapter.callable_spec(arm, build, run_seed=seed),
        cfgs=rld_adapter.load_eval_configs(),
        tags=runner.RowTags(
            arm, training_teacher(ckpt["config"]), seed, ta, k, ensemble, latency_steps=delay or 0
        ),
        appearance_shift=appearance_shift,
        contract_variant=str(ckpt["obs_variant"]),
    )


def summarise_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Successes, outcome counts and the touchdowns' p95 closing speed (m/s, model scale)."""
    speeds = np.asarray([float(r["closing_speed_normal_m_s"]) for r in rows], dtype=np.float64)
    speeds = speeds[np.isfinite(speeds)]
    outcomes = Counter(str(r["outcome"]) for r in rows)
    return {
        "n": len(rows),
        "success": outcomes["success"],
        "outcomes": dict(sorted(outcomes.items())),
        "p95_closing_speed_m_s": (
            float(rld_adapter.stats.quantile_linear(speeds, P95)) if speeds.size else math.inf
        ),
    }


def choose(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Apply the selection rule to candidates listed in training order."""
    return min(results, key=lambda r: (-r["success"], r["p95_closing_speed_m_s"]))


def export_weights(checkpoint: Path, out: Path) -> None:
    """Write a checkpoint's EMA weights without the optimizer and raw weights."""
    ckpt = read_checkpoint(checkpoint)
    keys = ("format", "arm", "kind", "obs_variant", "config", "run_seed", "stage", "stage_step")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**{k: ckpt[k] for k in keys}, "ema": ckpt["ema"]}, out)


def select_run(run_dir: Path, weights: Path, *, workers: int) -> Mapping[str, Any]:
    """Fly a run's checkpoints (last stage only), pick one and write its EMA weights."""
    paths = sorted((run_dir / "checkpoints").glob("s*_step*.pt"))
    if not paths:
        raise FileNotFoundError(f"{run_dir}: no checkpoints")
    last_stage = paths[-1].name.split("_")[0]
    episodes = data_episodes.read_split(data_episodes.SELECT_NAME)
    results = []
    for path in (p for p in paths if p.name.startswith(f"{last_stage}_")):
        rows = runner.run_task(flight_task(path, episodes), workers=workers)
        results.append({"checkpoint": path.name, **summarise_rows(rows)})
        print(f"{run_dir.parent.name} {run_dir.name} {results[-1]}", flush=True)
    best = choose(results)
    record = {"selected": best, "candidates": results}
    (run_dir / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    export_weights(run_dir / "checkpoints" / best["checkpoint"], weights)
    print(f"selected {best['checkpoint']} ({best['success']}/{best['n']}) -> {weights}")
    return best
