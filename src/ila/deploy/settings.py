"""``configs/deploy/bench.yaml`` as a dataclass."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import yaml

from ila.rld_adapter import REPO_ROOT

BENCH_YAML: Final[Path] = REPO_ROOT / "configs" / "deploy" / "bench.yaml"

# Reference of every parity check, and the fallback when no provider passes.
REFERENCE: Final[str] = "torch_cpu_fp32"


@dataclass(frozen=True)
class BenchSettings:
    """Export, parity and latency settings."""

    arm_seeds: Mapping[str, int]
    dp_ta: int
    dp_k: int
    opset: int
    precisions: tuple[str, ...]
    n_inputs: int
    draw_seed: int
    noise_episode_key: int
    eps_max_abs: float
    action_max_abs: float
    closed_loop_max_flips: int
    providers: tuple[str, ...]
    unscored: tuple[str, ...]
    workers_cpu: int
    workers_gpu: int
    chunk: int
    warmup_iters: int
    timed_iters: int
    threads: int
    k_loop: tuple[int, ...]
    control_period_ms: float

    @property
    def scored(self) -> tuple[str, ...]:
        """Providers whose latency may set the control delay."""
        return tuple(p for p in self.providers if p != REFERENCE and p not in self.unscored)

    def with_providers(self, providers: Sequence[str]) -> BenchSettings:
        """The same settings restricted to some providers (and the reference)."""
        return replace(self, providers=(REFERENCE, *(p for p in providers if p != REFERENCE)))


def is_gpu(provider: str) -> bool:
    """Whether a provider computes on the GPU."""
    return "cuda" in provider or "trt" in provider


def precision_of(provider: str) -> str:
    """Graph precision a provider runs."""
    return "fp16" if provider.endswith("_fp16") else "fp32"


def load_settings(path: Path = BENCH_YAML) -> BenchSettings:
    """Read ``configs/deploy/bench.yaml``."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    arms, inputs, latency = raw["arms"], raw["inputs"], raw["latency"]
    return BenchSettings(
        arm_seeds={arm: int(spec["seed"]) for arm, spec in arms.items()},
        dp_ta=int(arms["dp"]["Ta"]),
        dp_k=int(arms["dp"]["K"]),
        opset=int(raw["opset"]),
        precisions=tuple(raw["precisions"]),
        n_inputs=int(inputs["n"]),
        draw_seed=int(inputs["draw_seed"]),
        noise_episode_key=int(inputs["noise_episode_key"]),
        eps_max_abs=float(raw["parity"]["eps_max_abs"]),
        action_max_abs=float(raw["parity"]["action_max_abs"]),
        closed_loop_max_flips=int(raw["parity"]["closed_loop_max_flips"]),
        providers=tuple(raw["providers"]),
        unscored=tuple(raw["unscored"]),
        workers_cpu=int(raw["closed_loop"]["workers_cpu"]),
        workers_gpu=int(raw["closed_loop"]["workers_gpu"]),
        chunk=int(raw["closed_loop"]["chunk"]),
        warmup_iters=int(latency["warmup_iters"]),
        timed_iters=int(latency["timed_iters"]),
        threads=int(latency["threads"]),
        k_loop=tuple(int(k) for k in latency["k_loop"]),
        control_period_ms=float(raw["control_period_ms"]),
    )
