"""DAgger rollouts: the student flies, the teacher labels every visited state.

In iteration ``i`` the teacher's action is executed with probability ``beta_i`` at each step, else
the student's (Ross et al., AISTATS 2011).
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from numpy.typing import NDArray

from ila import rld_adapter
from ila.data import collect
from ila.data import episodes as data_episodes
from ila.data.store import EpisodeRecord
from ila.eval import runner
from ila.obs.split import ObsContract
from ila.policies.registry import load_student
from ila.render.camera import Frame

BETA_LABEL: Final[str] = "dagger_beta"


@functools.cache
def betas() -> tuple[float, ...]:
    """Teacher-execution probability of each iteration (``configs/data/demos.yaml``)."""
    raw = yaml.safe_load(data_episodes.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    return tuple(float(b) for b in raw["dagger"]["beta"])


def rollout_store_path(data_root: Path, run_seed: int, iteration: int) -> Path:
    """``<data_root>/dagger/bc_dagger/s<run_seed>/iter<iteration>.h5``."""
    return Path(data_root) / "dagger" / "bc_dagger" / f"s{run_seed}" / f"iter{iteration}.h5"


def coin_entropy(run_seed: int, iteration: int, episode_seed: int) -> list[int]:
    """Return the entropy words of one episode's coin."""
    label = data_episodes.label_entropy(BETA_LABEL)
    return [int(run_seed), label, int(iteration), int(episode_seed)]


class BetaCoin:
    """One episode's coin: :meth:`draw` once per control step, in order."""

    def __init__(self, beta: float, run_seed: int, iteration: int, episode_seed: int) -> None:
        """Seed the episode's generator."""
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self.beta = float(beta)
        self._rng = np.random.default_rng(
            np.random.SeedSequence(coin_entropy(run_seed, iteration, episode_seed))
        )

    def draw(self) -> bool:
        """Whether the next step executes the teacher's action."""
        return float(self._rng.random()) < self.beta


@dataclass(frozen=True)
class DaggerTask:
    """One picklable unit of rollout work."""

    collection: collect.Collection
    episodes: tuple[tuple[int, rld_adapter.ListedEpisode], ...]
    cfgs: rld_adapter.EvalConfigs
    run_seed: int
    iteration: int
    beta: float
    student_ckpt: str


class DaggerRecorder:
    """Flies the beta mixture and records the teacher's label at every visited state."""

    def __init__(
        self, task: DaggerTask, teacher: rld_adapter.EvalPolicy, student: Any, contract: ObsContract
    ) -> None:
        self.task = task
        self.teacher = teacher
        self.student = student
        self.window = runner.StudentWindow(contract)
        self._index = {collect.episode_key(e): j for j, e in task.episodes}
        self.buffers: list[collect.EpisodeBuffer] = []

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        """Reset teacher, student and window; seed the coin."""
        seed = int(listed.episode_seed)
        self.teacher.reset(seed, None)
        self.student.reset(seed, None)
        self.window.clear()
        self._coin = BetaCoin(self.task.beta, self.task.run_seed, self.task.iteration, seed)
        j = self._index[collect.episode_key(listed)]
        self.buffers.append(collect.EpisodeBuffer(listed, j, "ppo"))

    def act(self, step: int, obs: NDArray[Any], frame: Frame | None) -> NDArray[np.float64]:
        """Label the observation, query the student, record, return the executed action."""
        label = np.asarray(self.teacher.act(obs), dtype=np.float64)
        si = self.window.push(step, obs, frame)
        proposed = self.student.act_vision(si.images, si.proprio)
        executed = collect.executable(label if self._coin.draw() else proposed)
        self.buffers[-1].add(frame, obs, label, executed)
        return executed


def dagger_chunk(task: DaggerTask) -> list[EpisodeRecord]:
    """Fly and record one chunk of episodes."""
    teacher = rld_adapter.teacher("ppo", task.cfgs)
    student = load_student(task.student_ckpt)
    recorders: list[DaggerRecorder] = []

    def make(cfgs: rld_adapter.EvalConfigs, contract: ObsContract) -> runner.Actor:
        del cfgs
        recorders.append(DaggerRecorder(task, teacher, student, contract))
        return recorders[0]

    flight = runner.FlightTask(
        episodes=[e for _, e in task.episodes],
        spec=rld_adapter.teacher_spec("ppo"),
        cfgs=task.cfgs,
        tags=runner.RowTags(arm="dagger", teacher="T_ppo", student_seed=task.run_seed),
    )
    rows = runner.fly_chunk(flight, make)
    return [
        b.record(task.collection, r, beta=task.beta, dagger_iteration=task.iteration)
        for b, r in zip(recorders[0].buffers, rows, strict=True)
    ]


def run_iteration(
    *,
    run_seed: int,
    iteration: int,
    student_ckpt: Path,
    data_root: Path,
    workers: int = runner.DEFAULT_WORKERS,
    chunk: int = runner.DEFAULT_CHUNK,
    limit: int | None = None,
) -> Path:
    """Fly one DAgger iteration and return its store; an existing store is reused."""
    store = rollout_store_path(data_root, run_seed, iteration)
    if store.is_file():
        print(f"DAgger iteration {iteration}: reusing {store}", flush=True)
        return store
    splits = data_episodes.load_splits_config()
    rows = data_episodes.read_split(splits.dagger_split)
    indices: Sequence[int] = splits.dagger_indices(iteration)[:limit]
    beta = betas()[iteration - 1]
    collection = collect.Collection(
        name=f"bc_dagger_s{run_seed}_iter{iteration}",
        teacher="T_ppo",
        n=len(indices),
        split=splits.dagger_split,
    )
    cfgs = rld_adapter.load_eval_configs()
    pairs = tuple((j, rows[j]) for j in indices)
    tasks = [
        DaggerTask(
            collection, pairs[i : i + chunk], cfgs, run_seed, iteration, beta, str(student_ckpt)
        )
        for i in range(0, len(pairs), chunk)
    ]
    results = runner.map_tasks(dagger_chunk, tasks, workers)
    attrs = {
        "collection": collection.name,
        "teacher": "T_ppo",
        "dart_sigma": 0.0,
        "beta": beta,
        "split_file": f"{collection.split}.parquet",
    }
    records = itertools.chain.from_iterable(results)
    summary = collect.write_store(store, attrs, records, overwrite=False)
    print(
        f"DAgger iteration {iteration}: beta {beta}, {summary['episodes']} episodes, "
        f"outcomes {summary['outcomes']}",
        flush=True,
    )
    return store
