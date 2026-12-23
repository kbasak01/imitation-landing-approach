"""Training configs: ``configs/train/*.yaml`` as dataclasses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ila.data.episodes import load_splits_config
from ila.policies.registry import Kind, load_train_yaml, network_kind


@dataclass(frozen=True)
class EMAConfig:
    """Exponential moving average of the weights: constant decay, or the diffusion warm-up."""

    decay: float | None = None
    power: float = 0.0
    max_value: float = 1.0

    @classmethod
    def from_value(cls, value: Any) -> EMAConfig:
        """Build from the YAML ``ema`` value: a float, or ``{power, max_value}``."""
        if isinstance(value, Mapping):
            return cls(power=float(value["power"]), max_value=float(value["max_value"]))
        return cls(decay=float(value))

    def decay_at(self, n_update: int) -> float:
        """Decay of the ``n_update``-th update (1-based)."""
        if self.decay is not None:
            return self.decay
        # As in diffusion_policy's EMAModel, whose step counter lags the update count by two.
        step = max(0, n_update - 2)
        return max(0.0, min(1.0 - float((1.0 + step) ** -self.power), self.max_value))


@dataclass(frozen=True)
class OptimConfig:
    """AdamW with linear warm-up and cosine decay."""

    lr: float
    weight_decay: float
    warmup_steps: int


@dataclass(frozen=True)
class IterationSchedule:
    """Schedule shared by ``bc_dagger`` and ``bc_matched``: add episodes, train warm-started."""

    n: int
    add_per_iteration: int
    first_added: int
    steps_per_iteration: int
    warmup_steps: int

    def added_range(self, iteration: int) -> range:
        """Demo-stream indices iteration ``iteration`` (1-based) adds."""
        if not 1 <= iteration <= self.n:
            raise ValueError(f"no iteration {iteration} (1 .. {self.n})")
        first = self.first_added + self.add_per_iteration * (iteration - 1)
        return range(first, first + self.add_per_iteration)


@dataclass(frozen=True)
class TrainConfig:
    """One arm's training config."""

    arm: str
    kind: Kind
    raw: Mapping[str, Any]
    collection: str
    first_n: int
    success_filter: bool
    obs_variant: str
    steps: int
    batch_size: int
    precision: Literal["bf16", "fp32"]
    ema: EMAConfig
    optim: OptimConfig
    checkpoint_every: int
    seeds: tuple[int, ...]
    iterations: IterationSchedule | None = None
    on_policy: bool = False

    @classmethod
    def load(cls, path: Path, *, sigma: float | None = None) -> TrainConfig:
        """Load a train config; ``sigma`` replaces the DART noise level of ``bc_dart``."""
        raw = load_train_yaml(path)
        data, optim = raw["data"], raw["optim"]
        collection = str(data["collection"])
        if collection == "dart":
            collection = f"dart_{float(data['sigma'] if sigma is None else sigma):.2f}"
        elif sigma is not None:
            raise ValueError(f"{raw['arm']} takes no DART sigma")
        iterations = None
        if "schedule" in raw:
            s = raw["schedule"]
            iterations = IterationSchedule(
                n=int(s["iterations"]),
                add_per_iteration=int(s["add_episodes_per_iteration"]),
                first_added=int(s["first_added"]),
                steps_per_iteration=int(s["steps_per_iteration"]),
                warmup_steps=int(s["warmup_steps"]),
            )
        elif "dagger" in raw:
            iterations = _dagger_schedule(int(raw["dagger"]["warmup_steps"]))
        return cls(
            arm=str(raw["arm"]),
            kind=network_kind(raw),
            raw=raw,
            collection=collection,
            first_n=int(data["first_n"]) if iterations is None else iterations.first_added,
            success_filter=bool(raw["success_filter"]),
            obs_variant=str(raw.get("obs_variant", "default")),
            steps=int(raw["steps"]),
            batch_size=int(raw["batch_size"]),
            precision=raw["precision"],
            ema=EMAConfig.from_value(raw["ema"]),
            optim=OptimConfig(
                float(optim["lr"]), float(optim["weight_decay"]), int(optim["warmup_steps"])
            ),
            checkpoint_every=int(raw["checkpoint_every"]),
            seeds=tuple(int(s) for s in raw["seeds"]),
            iterations=iterations,
            on_policy="dagger" in raw,
        )


def _dagger_schedule(warmup_steps: int) -> IterationSchedule:
    splits = load_splits_config()
    return IterationSchedule(
        n=splits.dagger_iterations,
        add_per_iteration=splits.dagger_per_iteration,
        first_added=splits.dagger_first_index,
        steps_per_iteration=splits.dagger_steps_per_iteration,
        warmup_steps=warmup_steps,
    )
