"""Training loop: AdamW, cosine schedule with warm-up, bf16 autocast, EMA, checkpoints, resume.

A run has one stage, or five for the iterated arms (``bc_dagger``, ``bc_matched``), which start
from the ``bc`` run of the same seed and add 200 labelled episodes per stage. Every batch, crop and
noise draw is a pure function of (seed, stage, step), so an interrupted run resumes exactly.
"""

from __future__ import annotations

import copy
import functools
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch import nn

from ila.data.store import DemoStore
from ila.obs.split import load_contract
from ila.policies.bc import BCNet
from ila.policies.dp.policy import DiffusionPolicyNet, ddpm_loss
from ila.policies.modular import ModularEstimator, estimator_loss
from ila.policies.registry import CHECKPOINT_FORMAT, Net, build_net_from_config, read_checkpoint
from ila.policies.state_mlp import StateMLP
from ila.train.config import EMAConfig, TrainConfig
from ila.train.dataset import (
    BCWindowDataset,
    DPChunkDataset,
    EstimatorDataset,
    FrameTable,
    StateDataset,
    mean_std,
)
from ila.train.sampling import STREAM_CROP, STREAM_NOISE, EpochSampler, choose_episodes

type Dataset = BCWindowDataset | StateDataset

ADAMW_BETAS: Final[tuple[float, float]] = (0.9, 0.999)
ADAMW_EPS: Final[float] = 1e-8
PREFETCH: Final[int] = 4
LOG_EVERY: Final[int] = 100


def lr_multiplier(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then cosine decay to zero (diffusers' ``cosine`` schedule)."""
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


class EMA:
    """Exponential moving average of a network's parameters; buffers are copied."""

    def __init__(self, net: Net, cfg: EMAConfig) -> None:
        """Start the average at ``net``'s current weights."""
        self.cfg = cfg
        self.model: Net = copy.deepcopy(net).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, net: nn.Module) -> None:
        """Fold ``net``'s parameters in."""
        self.updates += 1
        d = self.cfg.decay_at(self.updates)
        averaged = list(self.model.parameters())
        current = [p.detach() for p in net.parameters()]
        if d == 0.0:
            for e, p in zip(averaged, current, strict=True):
                e.copy_(p)
        else:
            torch._foreach_lerp_(averaged, current, 1.0 - d)
        self.copy_buffers(net)

    @torch.no_grad()
    def copy_buffers(self, net: nn.Module) -> None:
        """Copy ``net``'s buffers (the input and target normalisers)."""
        for e, b in zip(self.model.buffers(), net.buffers(), strict=True):
            e.copy_(b)

    def load(self, state: Mapping[str, torch.Tensor], updates: int) -> None:
        """Restore weights and the update count."""
        self.model.load_state_dict(dict(state))
        self.updates = int(updates)


@dataclass(frozen=True)
class RunSpec:
    """One training run: an arm, a seed and where its files live."""

    cfg: TrainConfig
    run_seed: int
    run_dir: Path
    data_root: Path
    device: str = "cuda"
    init_from: Path | None = None  # iterated arms: the bc run's last checkpoint
    rollout_workers: int = 24
    max_steps: int | None = None  # stop early (for a quick test)


@dataclass(frozen=True)
class Stage:
    """One schedule segment, with a fresh AdamW and cosine schedule."""

    index: int
    steps: int
    warmup: int


def build_stages(cfg: TrainConfig) -> list[Stage]:
    """Return the run's stages from its config."""
    it = cfg.iterations
    if it is None:
        return [Stage(0, cfg.steps, cfg.optim.warmup_steps)]
    return [Stage(i, it.steps_per_iteration, it.warmup_steps) for i in range(1, it.n + 1)]


def checkpoint_path(run_dir: Path, stage: int, stage_step: int) -> Path:
    """``<run_dir>/checkpoints/s<stage>_step<step>.pt``."""
    return run_dir / "checkpoints" / f"s{stage}_step{stage_step:06d}.pt"


def last_checkpoint(run_dir: Path) -> Path | None:
    """Return a run's latest checkpoint, or ``None``."""
    ckpts = sorted((run_dir / "checkpoints").glob("s*_step*.pt"))
    return ckpts[-1] if ckpts else None


def _wrap_table(cfg: TrainConfig, table: FrameTable) -> BCWindowDataset:
    n_obs_steps = load_contract(variant=cfg.obs_variant).n_obs_steps
    if cfg.kind == "dp":
        return DPChunkDataset(table, n_obs_steps, int(cfg.raw["horizons"]["horizon"]))
    return BCWindowDataset(table, n_obs_steps)


def load_stage_data(spec: RunSpec, stage: Stage) -> Dataset:
    """Load a stage's episodes; for ``bc_dagger``, fly this iteration's rollouts first."""
    cfg = spec.cfg
    path = spec.data_root / "demos" / f"{cfg.collection}.h5"
    with DemoStore(path) as store:
        names = choose_episodes(store, cfg.first_n, cfg.success_filter)
        if cfg.kind == "state":
            return StateDataset(store, names)
        if cfg.kind == "modular":
            return EstimatorDataset.from_store(store, names, load_contract().n_obs_steps)
        tables = [FrameTable.from_store(store, names, cfg.obs_variant)]
        it = cfg.iterations
        if it is not None and not cfg.on_policy:
            for i in range(1, stage.index + 1):
                added = it.added_range(i)
                names = choose_episodes(store, len(added), cfg.success_filter, start=added.start)
                tables.append(FrameTable.from_store(store, names, cfg.obs_variant))
    if cfg.on_policy:
        tables += [_rollout_table(spec, i, stage.steps) for i in range(1, stage.index + 1)]
    return _wrap_table(cfg, FrameTable.concat(tables) if len(tables) > 1 else tables[0])


def _rollout_table(spec: RunSpec, iteration: int, stage_steps: int) -> FrameTable:
    """Frames of one DAgger iteration, flown by the previous iteration's last EMA weights."""
    from ila.data.dagger import run_iteration  # lazy: imports the simulator

    if iteration == 1:
        assert spec.init_from is not None
        student = spec.init_from
    else:
        student = checkpoint_path(spec.run_dir, iteration - 1, stage_steps)
    path = run_iteration(
        run_seed=spec.run_seed,
        iteration=iteration,
        student_ckpt=student,
        data_root=spec.data_root,
        workers=spec.rollout_workers,
    )
    with DemoStore(path) as store:
        return FrameTable.from_store(store, store.episodes(), spec.cfg.obs_variant)


@dataclass
class StepInput:
    """One step's batch and random draws."""

    batch: dict[str, torch.Tensor]
    crop: torch.Generator
    noise: torch.Tensor | None = None
    timestep: torch.Tensor | None = None


def make_input(cfg: TrainConfig, data: Dataset, sampler: EpochSampler, step: int) -> StepInput:
    """Build one step's input on the CPU."""
    arrays = data.batch(sampler.indices(step))
    batch = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}
    if torch.cuda.is_available():
        batch = {k: v.pin_memory() for k, v in batch.items()}
    out = StepInput(batch, torch.Generator().manual_seed(sampler.seed(step, STREAM_CROP)))
    if cfg.kind == "dp":
        g = torch.Generator().manual_seed(sampler.seed(step, STREAM_NOISE))
        n_train = int(cfg.raw["noise_scheduler"]["num_train_timesteps"])
        out.noise = torch.randn(batch["target"].shape, generator=g, dtype=torch.float32)
        out.timestep = torch.randint(0, n_train, (cfg.batch_size,), generator=g)
    return out


def prefetch(make: Callable[[int], StepInput], start: int, stop: int) -> Iterator[StepInput]:
    """Yield step inputs in order, prepared a few steps ahead by two threads."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue = [pool.submit(make, s) for s in range(start, min(stop, start + PREFETCH))]
        for step in range(start + len(queue), stop + len(queue)):
            future = queue.pop(0)
            if step < stop:
                queue.append(pool.submit(make, step))
            yield future.result()


def forward_loss(net: Net, inp: StepInput, device: torch.device) -> torch.Tensor:
    """Per-sample loss ``float32[B]``."""
    b = {k: v.to(device, non_blocking=True) for k, v in inp.batch.items()}
    if isinstance(net, StateMLP):
        return ((net(b["obs"]).float() - b["target"]) ** 2).mean(dim=-1)
    images, proprio, target = b["images"], b["proprio"], b["target"]
    if isinstance(net, BCNet):
        return ((net(images, proprio, inp.crop).float() - target) ** 2).mean(dim=-1)
    if isinstance(net, ModularEstimator):
        return estimator_loss(net, images, proprio, target, inp.crop)
    assert isinstance(net, DiffusionPolicyNet)
    assert inp.noise is not None and inp.timestep is not None
    noise, k = inp.noise.to(device), inp.timestep.to(device)
    return ddpm_loss(net, images, proprio, target, noise, k, inp.crop)


@torch.no_grad()
def fit_normalisers(net: Net, data: Dataset) -> None:
    """Set the input (and target) normalisers from the training frames."""

    def fill(mean: torch.Tensor, std: torch.Tensor, frames: Any) -> None:
        for buffer, value in zip((mean, std), mean_std(frames), strict=True):
            buffer.copy_(torch.from_numpy(value))

    if isinstance(net, StateMLP):
        assert isinstance(data, StateDataset)
        fill(net.obs_mean, net.obs_std, data.obs)
        return
    assert isinstance(data, BCWindowDataset)
    fill(net.encoder.proprio_mean, net.encoder.proprio_std, data.table.proprio)
    if isinstance(net, ModularEstimator):
        assert isinstance(data, EstimatorDataset)
        fill(net.target_mean, net.target_std, data.targets)


def _save(
    spec: RunSpec, net: Net, ema: EMA, opt: torch.optim.Optimizer, stage: int, stage_step: int
) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "arm": spec.cfg.arm,
        "kind": spec.cfg.kind,
        "obs_variant": spec.cfg.obs_variant,
        "config": dict(spec.cfg.raw),
        "run_seed": spec.run_seed,
        "stage": stage,
        "stage_step": stage_step,
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": {k: v.detach().cpu() for k, v in ema.model.state_dict().items()},
        "ema_updates": ema.updates,
        "optimizer": opt.state_dict(),
    }
    path = checkpoint_path(spec.run_dir, stage, stage_step)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_run(spec: RunSpec) -> Net:
    """Train a run, or resume it from its last checkpoint; return the EMA network."""
    cfg = spec.cfg
    device = torch.device(spec.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    spec.run_dir.mkdir(parents=True, exist_ok=True)
    stages = build_stages(cfg)

    net = build_net_from_config(cfg.kind, cfg.raw, spec.run_seed, cfg.obs_variant)
    ema = EMA(net, cfg.ema)
    resume = last_checkpoint(spec.run_dir)
    source = resume if resume is not None else spec.init_from
    if source is None and cfg.iterations is not None:
        raise ValueError(f"{cfg.arm} starts from the bc run of the same seed (init_from)")
    ckpt = None if source is None else read_checkpoint(source)
    if ckpt is not None:
        print(f"starting from {source}", flush=True)
        net.load_state_dict(ckpt["model"])
        ema.load(ckpt["ema"], ckpt["ema_updates"])
    net.to(device)
    ema.model.to(device)

    for stage in stages:
        first = 0
        if resume is not None and ckpt is not None:
            if stage.index < ckpt["stage"]:
                continue
            first = int(ckpt["stage_step"]) if stage.index == ckpt["stage"] else 0
        if first >= stage.steps:
            continue
        data = load_stage_data(spec, stage)
        print(f"stage {stage.index}: {len(data)} training frames", flush=True)
        if ckpt is None:
            fit_normalisers(net, data)
            ema.copy_buffers(net)
        opt = torch.optim.AdamW(
            net.parameters(),
            lr=cfg.optim.lr,
            weight_decay=cfg.optim.weight_decay,
            betas=ADAMW_BETAS,
            eps=ADAMW_EPS,
        )
        if first > 0 and ckpt is not None:
            opt.load_state_dict(ckpt["optimizer"])
        _train_stage(spec, stage, net, ema, opt, data, first)
        if spec.max_steps is not None:
            break
    return ema.model


def _train_stage(
    spec: RunSpec,
    stage: Stage,
    net: Net,
    ema: EMA,
    opt: torch.optim.Optimizer,
    data: Dataset,
    first: int,
) -> None:
    cfg, device = spec.cfg, torch.device(spec.device)
    stop = stage.steps if spec.max_steps is None else min(stage.steps, spec.max_steps)
    sampler = EpochSampler(len(data), cfg.batch_size, spec.run_seed, stage.index)
    inputs = prefetch(functools.partial(make_input, cfg, data, sampler), first, stop)
    net.train()
    total, count, start = torch.zeros((), device=device), 0, time.perf_counter()
    for step, inp in enumerate(inputs, start=first):
        lr = cfg.optim.lr * lr_multiplier(step, stage.steps, stage.warmup)
        for group in opt.param_groups:
            group["lr"] = lr
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=cfg.precision == "bf16"
        ):
            loss = forward_loss(net, inp, device).mean()
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        opt.step()
        ema.update(net)
        total += loss.detach()
        count += 1
        done = step + 1
        if done % LOG_EVERY == 0 or done == stop:
            rate = count / (time.perf_counter() - start)
            _log(spec.run_dir, stage, done, float(total) / count, lr, rate)
            total, count, start = torch.zeros((), device=device), 0, time.perf_counter()
        if done % cfg.checkpoint_every == 0 or done == stage.steps:
            _save(spec, net, ema, opt, stage.index, done)


def _log(run_dir: Path, stage: Stage, step: int, loss: float, lr: float, rate: float) -> None:
    print(
        f"stage {stage.index} step {step}/{stage.steps} loss {loss:.6f} {rate:.1f} steps/s",
        flush=True,
    )
    record = {"stage": stage.index, "step": step, "loss": loss, "lr": lr, "steps_per_s": rate}
    with (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    if not math.isfinite(loss):
        raise RuntimeError(f"loss is {loss} at stage {stage.index}, step {step}")
