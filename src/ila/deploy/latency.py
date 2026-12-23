"""Batch-1 latency of the exported policies, one configuration per process."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from ila.deploy.backends import Backend, disable_tf32, make_backend
from ila.deploy.parity import Reference, load_nets
from ila.deploy.settings import REFERENCE, BenchSettings, is_gpu, load_settings
from ila.rld_adapter import REPO_ROOT

# The row that times one full inference of each arm.
E2E_ROWS: Final[Mapping[str, str]] = {"bc_dagger": "bc_e2e", "dp": "dp_e2e"}


def latency_rows(settings: BenchSettings) -> tuple[str, ...]:
    """What is timed: full policies, and dp's parts."""
    loops = (f"dp_loop_K{k}" for k in settings.k_loop)
    return ("bc_e2e", "dp_encoder", "dp_denoise_step", *loops, "dp_unrolled_K10", "dp_e2e")


def row_arm(row: str) -> str:
    """The arm a row belongs to."""
    return "bc_dagger" if row == "bc_e2e" else "dp"


def _call(row: str, backend: Backend, ref: Reference) -> Callable[[int], Any]:
    """Return ``fn(i)``, one call of ``row`` on input ``i``."""
    images = [ref.images[i : i + 1] for i in range(len(ref.images))]
    proprio = [ref.proprio[i : i + 1] for i in range(len(images))]
    cond = [ref.cond[i : i + 1] for i in range(len(images))]
    noise = [ref.noise[i : i + 1] for i in range(len(images))]
    step = np.asarray([99], np.int64)
    if row == "bc_e2e":
        return lambda i: backend.call("bc", images[i], proprio[i])
    if row == "dp_encoder":
        return lambda i: backend.call("encoder", images[i], proprio[i])
    if row == "dp_denoise_step":
        return lambda i: backend.call("step", noise[i], step, cond[i])
    if row == "dp_unrolled_K10":
        return lambda i: backend.call("unrolled", cond[i], noise[i])
    if row == "dp_e2e":
        return lambda i: backend.dp_e2e(images[i], proprio[i], noise[i])
    k = int(row.removeprefix("dp_loop_K"))
    return lambda i: backend.loop(cond[i], noise[i], k)


def time_calls(
    fn: Callable[[int], Any], n_inputs: int, warmup: int, timed: int, sync: Callable[[], None]
) -> list[float]:
    """Untimed warm-up calls, then timed ones, each followed by ``sync`` (seconds)."""
    for i in range(warmup):
        fn(i % n_inputs)
    sync()
    samples = []
    for i in range(timed):
        start = time.perf_counter()
        fn(i % n_inputs)
        sync()
        samples.append(time.perf_counter() - start)
    return samples


def measure(row: str, provider: str, weights: Path, work_dir: Path) -> dict[str, float]:
    """Time one configuration in this process."""
    settings = load_settings()
    disable_tf32()
    torch.set_num_threads(settings.threads)
    ref = Reference.load(work_dir / "reference.npz")
    nets = load_nets(weights, settings)
    backend = make_backend(provider, nets, work_dir, threads=settings.threads)

    def sync() -> None:
        if is_gpu(provider):
            torch.cuda.synchronize()

    fn = _call(row, backend, ref)
    samples = time_calls(fn, len(ref.images), settings.warmup_iters, settings.timed_iters, sync)
    ms = np.asarray(samples) * 1e3
    p50, p90, p99 = np.percentile(ms, [50, 90, 99])
    return {
        "p50_ms": float(p50),
        "p90_ms": float(p90),
        "p99_ms": float(p99),
        "max_ms": float(ms.max()),
        "mean_ms": float(ms.mean()),
    }


def measure_in_child(row: str, provider: str, weights: Path, work_dir: Path) -> dict[str, float]:
    """Run :func:`measure` in a fresh process (TF32 must be off before CUDA starts)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        args = [row, provider, str(weights), str(work_dir), str(out)]
        subprocess.run(
            [sys.executable, "-m", "ila.deploy.latency", *args],
            check=True,
            cwd=REPO_ROOT,
            env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0"},
        )
        result: dict[str, float] = json.loads(out.read_text(encoding="utf-8"))
        return result


def delay_steps(p99_ms: float, control_period_ms: float) -> int:
    """``ceil(p99 / control period)``, in control steps."""
    if not (math.isfinite(p99_ms) and p99_ms > 0):
        raise ValueError(f"p99 must be finite and positive, got {p99_ms}")
    return math.ceil(p99_ms / control_period_ms)


def choose_delays(
    settings: BenchSettings,
    p99_ms: Mapping[tuple[str, str], float],
    passed: Mapping[tuple[str, str], bool],
) -> dict[str, dict[str, Any]]:
    """Per arm: the fastest scored provider that passes both parity checks, else the reference.

    ``p99_ms`` and ``passed`` are keyed by ``(arm, provider)``.
    """
    out = {}
    for arm in E2E_ROWS:
        usable = [p for p in settings.scored if passed.get((arm, p)) and (arm, p) in p99_ms]
        provider = min(usable, key=lambda p: p99_ms[(arm, p)], default=REFERENCE)
        p99 = p99_ms[(arm, provider)]
        out[arm] = {
            "d": delay_steps(p99, settings.control_period_ms),
            "provider": provider,
            "p99_ms": p99,
            "fallback": not usable,
        }
    return out


if __name__ == "__main__":
    row_, provider_, weights_, work_dir_, out_ = sys.argv[1:]
    result_ = measure(row_, provider_, Path(weights_), Path(work_dir_))
    Path(out_).write_text(json.dumps(result_), encoding="utf-8")
