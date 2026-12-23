"""Bootstrap statistics on success matrices ``(seeds, episodes)``.

Percentile intervals at 95 %. Episodes are shared by the compared policies and resampled jointly.
The generic estimators (Wilson, interquartile mean, paired bootstrap) come from ``rld``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import yaml

from ila import rld_adapter

type FloatArray = npt.NDArray[np.float64]

_MATRIX: Final[dict[str, Any]] = yaml.safe_load(
    Path(rld_adapter.REPO_ROOT / "configs" / "eval" / "matrix.yaml").read_text(encoding="utf-8")
)
SEED: Final[int] = int(_MATRIX["bootstrap_seed"])
IQM_REPS: Final[int] = int(_MATRIX["replicates"]["iqm_ci"])
PAIRED_REPS: Final[int] = int(_MATRIX["replicates"]["paired"])
CONFIDENCE: Final[float] = 0.95

_BATCH: Final[int] = 250  # replicates per vectorised batch (memory only)


@dataclass(frozen=True)
class Interval:
    """A point estimate with its 95 % interval."""

    estimate: float
    lo: float
    hi: float


def _percentiles(values: FloatArray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def wilson(k: int, n: int) -> Interval:
    """Success rate ``k / n`` with its Wilson interval."""
    lo, hi = rld_adapter.stats.wilson_interval(int(k), int(n))
    return Interval(k / n, float(lo), float(hi))


def iqm(success: FloatArray) -> Interval:
    """Interquartile mean over the seeds' success rates, stratified bootstrap."""
    est = rld_adapter.stats.stratified_bootstrap_ci(
        success.mean(axis=1, keepdims=True),
        rld_adapter.stats.iqm,
        reps=IQM_REPS,
        confidence=CONFIDENCE,
        seed=SEED,
    )
    return Interval(float(est.point), float(est.lo), float(est.hi))


def paired(a: FloatArray, b: FloatArray) -> Interval:
    """``mean(a) - mean(b)`` for different runs: seeds are resampled per policy."""
    est = rld_adapter.stats.paired_bootstrap(
        a, b, reps=PAIRED_REPS, confidence=CONFIDENCE, seed=SEED
    )
    return Interval(float(est.diff), float(est.lo), float(est.hi))


def same_runs(a: FloatArray, b: FloatArray, *, reps: int = PAIRED_REPS) -> Interval:
    """``mean(a) - mean(b)`` for the same checkpoints flown two ways: seeds resampled jointly."""
    if a.shape != b.shape:
        raise ValueError(f"same runs on the same episodes needed, got {a.shape}, {b.shape}")
    n_s, n_e = a.shape
    per_run = a - b
    rng = np.random.default_rng(SEED)
    values = []
    for start in range(0, reps, _BATCH):
        size = min(_BATCH, reps - start)
        seeds = rng.integers(0, n_s, size=(size, n_s))
        episodes = rng.integers(0, n_e, size=(size, n_e))
        per_episode = per_run[seeds].mean(axis=1)
        values.append(np.take_along_axis(per_episode, episodes, axis=1).mean(axis=1))
    return Interval(float(a.mean() - b.mean()), *_percentiles(np.concatenate(values)))


def gaps(
    state: FloatArray, vision: FloatArray, teacher: FloatArray, *, reps: int = PAIRED_REPS
) -> tuple[Interval, Interval, Interval]:
    """Perception gap ``S(state) - S(vision)``, imitation gap ``S(teacher) - S(state)``, and
    their difference, from one joint bootstrap."""
    n_e = state.shape[1]
    if vision.shape[1] != n_e or teacher.shape != (1, n_e):
        raise ValueError("the three policies must fly the same episodes; the teacher has one seed")
    rng = np.random.default_rng(SEED)
    perception, imitation = [], []

    def resample(x: FloatArray, seeds: Any, episodes: Any) -> FloatArray:
        per_episode = x[seeds].mean(axis=1)
        out: FloatArray = np.take_along_axis(per_episode, episodes, axis=1).mean(axis=1)
        return out

    for start in range(0, reps, _BATCH):
        size = min(_BATCH, reps - start)
        seeds_s = rng.integers(0, state.shape[0], size=(size, state.shape[0]))
        seeds_v = rng.integers(0, vision.shape[0], size=(size, vision.shape[0]))
        episodes = rng.integers(0, n_e, size=(size, n_e))
        s = resample(state, seeds_s, episodes)
        perception.append(s - resample(vision, seeds_v, episodes))
        imitation.append(teacher[0][episodes].mean(axis=1) - s)
    p, i = np.concatenate(perception), np.concatenate(imitation)
    p0 = float(state.mean() - vision.mean())
    i0 = float(teacher.mean() - state.mean())
    return (
        Interval(p0, *_percentiles(p)),
        Interval(i0, *_percentiles(i)),
        Interval(p0 - i0, *_percentiles(p - i)),
    )


def wasserstein_1(a: FloatArray, b: FloatArray) -> float:
    """Exact 1-D Wasserstein-1 distance between two samples, in their units."""
    x, y = np.sort(a), np.sort(b)
    grid = np.sort(np.concatenate([x, y]))
    fa = np.searchsorted(x, grid[:-1], side="right") / x.size
    fb = np.searchsorted(y, grid[:-1], side="right") / y.size
    return float(np.sum(np.abs(fa - fb) * np.diff(grid)))


def wasserstein_contrast(
    a: FloatArray, b: FloatArray, ref: FloatArray, *, reps: int = PAIRED_REPS
) -> Interval:
    """``W1(a, ref) - W1(b, ref)`` of touchdown times; NaN marks an episode without touchdown."""

    def distance(x: FloatArray, y: FloatArray) -> float:
        return wasserstein_1(x[np.isfinite(x)], y[np.isfinite(y)])

    n_e = ref.shape[1]
    rng = np.random.default_rng(SEED)
    values = np.empty(reps)
    for r in range(reps):
        seeds_a = rng.integers(0, a.shape[0], size=a.shape[0])
        seeds_b = rng.integers(0, b.shape[0], size=b.shape[0])
        episodes = rng.integers(0, n_e, size=n_e)
        reference = ref[0][episodes]
        values[r] = distance(a[np.ix_(seeds_a, episodes)], reference) - distance(
            b[np.ix_(seeds_b, episodes)], reference
        )
    quantile = rld_adapter.stats.quantile_linear
    lo, hi = float(quantile(values, 0.025)), float(quantile(values, 0.975))
    return Interval(distance(a, ref) - distance(b, ref), lo, hi)
