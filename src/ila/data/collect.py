"""Demonstration collection: a teacher flies, and every step stores its frame, state and label."""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from numpy.typing import NDArray

from ila import rld_adapter
from ila.data import episodes as data_episodes
from ila.data import mix
from ila.data.dart import DartNoise
from ila.data.store import CTRL_HZ, DemoWriter, EpisodeMeta, EpisodeRecord
from ila.eval import runner
from ila.obs.split import ObsContract
from ila.render.camera import Frame

TEACHER_POLICIES: Final[Mapping[str, tuple[str, ...]]] = {
    "T_ppo": ("ppo",),
    "T_pid": ("pid_feedforward",),
    "T_mix": ("ppo", "gated"),
}


def executable(action: NDArray[Any]) -> NDArray[np.float64]:
    """Clip an action and round it to float32, so the stored action is exactly what ran."""
    clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    return clipped.astype(np.float32).astype(np.float64)


@dataclass(frozen=True)
class Collection:
    """One demonstration set (``configs/data/demos.yaml`` ``collections``)."""

    name: str
    teacher: str
    n: int
    split: str
    dart_sigma: float | None = None
    dart_seed: int = 0
    mix_seed: int = 0

    @property
    def policies(self) -> tuple[str, ...]:
        """The policies this collection may fly."""
        return TEACHER_POLICIES[self.teacher]


def load_collections(path: Path = data_episodes.DEFAULT_CONFIG) -> dict[str, Collection]:
    """Load every collection; ``dart`` becomes one per sigma (``dart_0.05``, ...)."""
    raw: Mapping[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    mix_seed = int(raw["teachers"]["T_mix"]["seed"])
    out: dict[str, Collection] = {}
    for key, spec in raw["collections"].items():
        n = int(spec["n"])
        split = data_episodes.demo_list_name(n, str(raw["demo_stream"]))
        for sigma in spec.get("sigma_grid", [None]):
            name = str(key) if sigma is None else f"{key}_{float(sigma):.2f}"
            out[name] = Collection(
                name=name,
                teacher=str(spec["teacher"]),
                n=n,
                split=split,
                dart_sigma=None if sigma is None else float(sigma),
                dart_seed=int(spec.get("seed", 0)),
                mix_seed=mix_seed,
            )
    return out


def collection_policies(
    collection: Collection, rows: Sequence[rld_adapter.ListedEpisode]
) -> list[str]:
    """Return the policy flown on each of a collection's episodes."""
    if collection.teacher == "T_mix":
        return mix.assign_rows(collection.mix_seed, rows[: collection.n])
    (only,) = collection.policies
    return [only] * collection.n


type DemoEpisode = tuple[int, rld_adapter.ListedEpisode, str]  # (stream index, episode, policy)


def episode_key(listed: rld_adapter.ListedEpisode) -> tuple[str, int, int]:
    """Identify an episode within one list."""
    return (listed.ss, int(listed.index), int(listed.episode_seed))


@dataclass
class EpisodeBuffer:
    """The steps of one episode while it is flown."""

    listed: rld_adapter.ListedEpisode
    demo_index: int
    policy: str
    images: list[NDArray[np.uint8]] = field(default_factory=list)
    obs: list[NDArray[np.float32]] = field(default_factory=list)
    label: list[NDArray[np.float32]] = field(default_factory=list)
    executed: list[NDArray[np.float32]] = field(default_factory=list)

    def add(
        self,
        frame: Frame | None,
        obs: NDArray[Any],
        label: NDArray[np.float64],
        executed: NDArray[np.float64],
    ) -> None:
        """Record one step."""
        if frame is None:
            raise ValueError("collection needs frames: render mode must be 'full'")
        self.images.append(np.array(frame.rgb, dtype=np.uint8, copy=True))
        self.obs.append(np.array(obs, dtype=np.float32, copy=True))
        self.label.append(label.astype(np.float32))
        self.executed.append(np.clip(executed, -1.0, 1.0).astype(np.float32))

    def record(
        self,
        collection: Collection,
        row: Mapping[str, Any],
        *,
        beta: float = 1.0,
        dagger_iteration: int = 0,
    ) -> EpisodeRecord:
        """Pair the steps with the episode's result row."""
        e, t_len = self.listed, len(self.obs)
        if int(row["steps"]) != t_len:
            raise RuntimeError(f"{episode_key(e)}: {t_len} recorded steps, row says {row['steps']}")
        meta = EpisodeMeta(
            collection=collection.name,
            demo_index=self.demo_index,
            ss=e.ss,
            index=int(e.index),
            vessel=e.vessel,
            heading_deg=float(e.heading_deg),
            speed_kn=float(e.speed_kn),
            realization_seed=int(e.realization_seed),
            episode_seed=int(e.episode_seed),
            t0_model_s=float(e.t0_model_s),
            teacher=collection.teacher,
            episode_teacher=self.policy,
            beta=float(beta),
            dart_sigma=collection.dart_sigma or 0.0,
            dagger_iteration=dagger_iteration,
            outcome=str(row["outcome"]),
            steps=t_len,
        )
        return EpisodeRecord.build(
            images=np.stack(self.images),
            teacher_obs=np.stack(self.obs),
            action_exec=np.stack(self.executed),
            label=np.stack(self.label),
            t_model_s=float(e.t0_model_s) + np.arange(t_len, dtype=np.float64) / CTRL_HZ,
            meta=meta,
        )


class DemoRecorder:
    """Flies the teacher (with DART noise, if any) and records every step."""

    def __init__(
        self,
        collection: Collection,
        teachers: Mapping[str, rld_adapter.EvalPolicy],
        episodes: Sequence[DemoEpisode],
    ) -> None:
        self.collection = collection
        self.teachers = teachers
        self._index = {episode_key(e): (j, policy) for j, e, policy in episodes}
        self._noise: DartNoise | None = None
        self.buffers: list[EpisodeBuffer] = []

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        """Reset the episode's teacher and seed its noise."""
        j, policy = self._index[episode_key(listed)]
        self._teacher = self.teachers[policy]
        self._teacher.reset(listed.episode_seed, None)
        sigma = self.collection.dart_sigma
        if sigma is not None:
            self._noise = DartNoise(sigma, self.collection.dart_seed, j, listed.episode_seed)
        self.buffers.append(EpisodeBuffer(listed, j, policy))

    def act(self, step: int, obs: NDArray[Any], frame: Frame | None) -> NDArray[np.float64]:
        """Label the observation, record the step, return the executed action."""
        del step
        label = np.asarray(self._teacher.act(obs), dtype=np.float64)
        executed = label if self._noise is None else executable(self._noise.executed(label))
        self.buffers[-1].add(frame, obs, label, executed)
        return executed


@dataclass(frozen=True)
class CollectTask:
    """One picklable unit of collection work."""

    collection: Collection
    episodes: tuple[DemoEpisode, ...]
    cfgs: rld_adapter.EvalConfigs


def collect_chunk(task: CollectTask) -> list[EpisodeRecord]:
    """Fly and record one chunk of episodes."""
    collection = task.collection
    teachers = {name: rld_adapter.teacher(name, task.cfgs) for name in collection.policies}
    recorder = DemoRecorder(collection, teachers, task.episodes)

    def make(cfgs: rld_adapter.EvalConfigs, contract: ObsContract) -> runner.Actor:
        del cfgs, contract
        return recorder

    flight = runner.FlightTask(
        episodes=[e for _, e, _ in task.episodes],
        spec=rld_adapter.teacher_spec(collection.policies[0]),
        cfgs=task.cfgs,
        tags=runner.RowTags(arm=f"demo:{collection.name}", teacher=collection.teacher),
    )
    rows = runner.fly_chunk(flight, make)
    return [b.record(collection, r) for b, r in zip(recorder.buffers, rows, strict=True)]


def write_store(
    path: Path, attrs: Mapping[str, Any], records: Iterable[EpisodeRecord], *, overwrite: bool
) -> dict[str, Any]:
    """Write records to a store and a summary next to it (``<store>.json``); return the summary."""
    tmp = path.with_name(path.name + ".tmp")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    metas = []
    with DemoWriter(tmp, attrs, overwrite=True) as writer:
        for record in records:
            writer.write(record)
            metas.append(record.meta)
    tmp.replace(path)
    outcomes = Counter(m.outcome for m in metas)
    summary = {
        **attrs,
        "episodes": len(metas),
        "frames": sum(m.steps for m in metas),
        "outcomes": dict(sorted(outcomes.items())),
        "success_rate": outcomes["success"] / len(metas),
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_collection(
    collection: Collection,
    out_path: Path,
    *,
    workers: int = runner.DEFAULT_WORKERS,
    chunk: int = runner.DEFAULT_CHUNK,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fly one collection (or its first ``limit`` episodes) into ``out_path``."""
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite to replace it")
    rows = data_episodes.read_split(collection.split)
    policies = collection_policies(collection, rows)
    n = collection.n if limit is None else min(int(limit), collection.n)
    indexed = tuple((j, rows[j], policies[j]) for j in range(n))
    cfgs = rld_adapter.load_eval_configs()
    tasks = [CollectTask(collection, indexed[i : i + chunk], cfgs) for i in range(0, n, chunk)]
    start = time.perf_counter()
    results = runner.map_tasks(collect_chunk, tasks, workers)
    attrs = {
        "collection": collection.name,
        "teacher": collection.teacher,
        "dart_sigma": collection.dart_sigma or 0.0,
        "beta": 1.0,
        "split_file": f"{collection.split}.parquet",
    }
    records = itertools.chain.from_iterable(results)
    summary = write_store(out_path, attrs, records, overwrite=overwrite)
    print(
        f"{collection.name}: {summary['episodes']} episodes, {summary['frames']} frames, "
        f"outcomes {summary['outcomes']}, {time.perf_counter() - start:.0f} s -> {out_path}"
    )
    return summary
