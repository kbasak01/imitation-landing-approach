"""Episode lists for training (``train`` pool) and checkpoint selection (``tune`` pool).

An episode is a deck-motion realization (sea state, heading, speed, vessel, seed) plus an episode
seed that fixes the start state. ``scripts/make_splits.py`` draws the lists from
``configs/data/demos.yaml`` and writes them to ``splits/*.parquet``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from ila import rld_adapter
from ila.rld_adapter import REPO_ROOT, EpisodeDraw, ListedEpisode

SPLITS_DIR: Final[Path] = REPO_ROOT / "splits"
DEFAULT_CONFIG: Final[Path] = REPO_ROOT / "configs" / "data" / "demos.yaml"
SELECT_NAME: Final[str] = "select"
PAD: Final[str] = "aft"

# Held out: never trained or selected on.
FORBIDDEN_SEA_STATES: Final[tuple[str, ...]] = ("SS6",)
FORBIDDEN_HEADINGS_DEG: Final[tuple[float, ...]] = (90.0,)


@dataclass(frozen=True)
class SplitsConfig:
    """The episode-list part of ``configs/data/demos.yaml``."""

    generator_seed: int
    select_per_ss: int
    sea_states: tuple[str, ...]
    demo_stream: str
    collection_sizes: Mapping[str, int]
    dagger_first_index: int
    dagger_iterations: int
    dagger_per_iteration: int
    dagger_steps_per_iteration: int

    def dagger_indices(self, iteration: int) -> range:
        """Demo-stream indices DAgger iteration ``iteration`` (1-based) flies."""
        if not 1 <= iteration <= self.dagger_iterations:
            raise ValueError(f"no DAgger iteration {iteration}")
        first = self.dagger_first_index + self.dagger_per_iteration * (iteration - 1)
        return range(first, first + self.dagger_per_iteration)

    @property
    def dagger_split(self) -> str:
        """The demo list whose rows the DAgger iterations fly."""
        end = self.dagger_first_index + self.dagger_iterations * self.dagger_per_iteration
        return demo_list_name(end, self.demo_stream)


def load_splits_config(path: Path = DEFAULT_CONFIG) -> SplitsConfig:
    """Load the episode-list settings of the demo-data config."""
    raw: Mapping[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    select, dagger = raw["select_list"], raw["dagger"]
    return SplitsConfig(
        generator_seed=int(raw["generator_seed"]),
        select_per_ss=int(select["per_ss"]),
        sea_states=tuple(str(v) for v in select["sea_states"]),
        demo_stream=str(raw["demo_stream"]),
        collection_sizes={str(k): int(v["n"]) for k, v in raw["collections"].items()},
        dagger_first_index=int(dagger["first_index"]),
        dagger_iterations=int(dagger["iterations"]),
        dagger_per_iteration=int(dagger["episodes_per_iteration"]),
        dagger_steps_per_iteration=int(dagger["steps_per_iteration"]),
    )


def demo_list_name(n: int, stream: str = "demos") -> str:
    """File stem of the first ``n`` episodes of a stream, e.g. ``demos_0-999``."""
    return f"{stream}_0-{n - 1}"


def label_entropy(label: str) -> int:
    """Return a stable 64-bit entropy value for a label."""
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")


def episode_rng(generator_seed: int, label: str, ss: str, index: int) -> np.random.Generator:
    """Return one episode's generator, a pure function of its coordinates."""
    entropy = [int(generator_seed), label_entropy(label), label_entropy(ss), int(index)]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def cell_order(generator_seed: int, label: str, ss: str, n_realizations: int) -> list[int]:
    """Return a cell's shuffled realization order."""
    entropy = [int(generator_seed), label_entropy(label), label_entropy(ss)]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    return [int(v) for v in rng.permutation(n_realizations)]


def deal_cell(
    candidates: Sequence[Any], *, generator_seed: int, label: str, ss: str, indices: Iterable[int]
) -> list[EpisodeDraw]:
    """Deal episodes of one (list, sea state) cell round-robin over its shuffled realizations."""
    order = cell_order(generator_seed, label, ss, len(candidates))
    draws = []
    for index in indices:
        spec = candidates[order[int(index) % len(order)]]
        rng = episode_rng(generator_seed, label, ss, int(index))
        draws.append(
            EpisodeDraw(
                regime=label,
                ss=ss,
                index=int(index),
                pad=PAD,
                vessel=str(spec.vessel),
                heading_deg=float(spec.heading_deg),
                speed_kn=float(spec.speed_kn),
                realization_seed=int(spec.seed),
                episode_seed=int(rng.integers(0, 2**31 - 1)),
                in_training_distribution=True,
            )
        )
    return draws


def _pool(cfgs: Any, name: str, sea_states: Sequence[str]) -> dict[str, list[Any]]:
    """The ``train`` or ``tune`` realizations by sea state."""
    train, tune = rld_adapter.dev_pool(cfgs.sim)
    specs = {"train": train, "tune": tune}[name]
    if any(
        s.sea_state in FORBIDDEN_SEA_STATES or float(s.heading_deg) in FORBIDDEN_HEADINGS_DEG
        for s in specs
    ):
        raise ValueError(f"the {name} pool holds a held-out sea state or heading")
    return {ss: [s for s in specs if s.sea_state == ss] for ss in sea_states}


def select_rows(cfg: SplitsConfig, *, workers: int = 1) -> list[ListedEpisode]:
    """Draw the selection list: ``select_per_ss`` ``tune`` episodes per sea state."""
    cfgs = rld_adapter.load_eval_configs()
    cells = _pool(cfgs, "tune", cfg.sea_states)
    draws = [
        d
        for ss in cfg.sea_states
        for d in deal_cell(
            cells[ss],
            generator_seed=cfg.generator_seed,
            label=SELECT_NAME,
            ss=ss,
            indices=range(cfg.select_per_ss),
        )
    ]
    return list(rld_adapter.resolve_draws(draws, cfgs, workers=workers, chunk=25))


def demo_rows(cfg: SplitsConfig, n: int, *, workers: int = 1) -> list[ListedEpisode]:
    """Draw the first ``n`` demo episodes from the ``train`` pool, sea states interleaved."""
    cfgs = rld_adapter.load_eval_configs()
    cells = _pool(cfgs, "train", cfg.sea_states)
    n_ss = len(cfg.sea_states)
    draws = []
    for j in range(n):
        ss = cfg.sea_states[j % n_ss]
        draws += deal_cell(
            cells[ss],
            generator_seed=cfg.generator_seed,
            label=cfg.demo_stream,
            ss=ss,
            indices=[j // n_ss],
        )
    return list(rld_adapter.resolve_draws(draws, cfgs, workers=workers, chunk=25))


def read_split(name: str, splits_dir: Path = SPLITS_DIR) -> list[ListedEpisode]:
    """Read one list from ``splits/``."""
    return rld_adapter.read_list(splits_dir / f"{name}.parquet")


_ARROW_TYPES: Final = {"str": pa.string(), "int": pa.int64(), "float": pa.float64()}


def write_split(name: str, rows: Sequence[ListedEpisode], out_dir: Path) -> Path:
    """Write one list as ``<name>.parquet``."""
    names = [f.name for f in fields(ListedEpisode)]
    columns = dict(zip(names, zip(*(astuple(r) for r in rows), strict=True), strict=True))
    schema = pa.schema(
        [(k, _ARROW_TYPES.get(type(v[0]).__name__, pa.bool_())) for k, v in columns.items()]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    table = pa.Table.from_pydict({k: list(v) for k, v in columns.items()}, schema=schema)
    pq.write_table(table, path, compression="snappy")
    return path
