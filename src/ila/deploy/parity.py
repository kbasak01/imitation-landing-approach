"""Do the exported policies act like torch fp32 on the CPU?

Open loop: 1000 observation windows the teacher visits on the select episodes. ``bc_dagger`` is
judged on its action, ``dp`` on the predicted noise at each of its ten denoising steps. Closed
loop: the 150 select episodes, judged on how many change their outcome.
"""

from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ila import rld_adapter
from ila.data import episodes as data_episodes
from ila.deploy.backends import Backend, make_backend
from ila.deploy.settings import REFERENCE, BenchSettings, is_gpu
from ila.eval import runner
from ila.obs.split import ObsContract
from ila.policies.dp.policy import (
    ChunkedDiffusionStudent,
    DiffusionPolicyNet,
    SeedTuple,
    ddim_sample,
    initial_noise,
)
from ila.policies.encoder import VisionStudentBase
from ila.policies.registry import Net, load_ema_net, read_checkpoint
from ila.train.select import flight_task

type Array = NDArray[Any]


def load_nets(weights: Path, settings: BenchSettings) -> dict[str, Net]:
    """The EMA networks of the exported arms, on the CPU."""
    return {
        arm: load_ema_net(read_checkpoint(weights / f"{arm}_s{seed}.pt")).eval()
        for arm, seed in settings.arm_seeds.items()
    }


class _RecordingTeacher(runner.TeacherActor):
    """Flies the teacher and keeps the window a student would see."""

    def __init__(self, policy: rld_adapter.EvalPolicy, contract: ObsContract) -> None:
        super().__init__(policy)
        self.window = runner.StudentWindow(contract)
        self.inputs: list[tuple[Array, Array]] = []

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        self.window.clear()
        super().begin(listed)

    def act(self, step: int, obs: Array, frame: Any) -> NDArray[np.float64]:
        si = self.window.push(step, obs, frame)
        self.inputs.append((si.images, si.proprio))
        return super().act(step, obs, frame)


def _record_chunk(task: runner.FlightTask) -> list[tuple[Array, Array]]:
    actors: list[_RecordingTeacher] = []

    def make(cfgs: rld_adapter.EvalConfigs, contract: ObsContract) -> runner.Actor:
        actors.append(_RecordingTeacher(task.spec.build(cfgs), contract))
        return actors[0]

    runner.fly_chunk(task, make)
    return actors[0].inputs


def record_inputs(settings: BenchSettings, *, workers: int) -> tuple[Array, Array]:
    """Fly the teacher on the select episodes and draw ``n_inputs`` windows."""
    task = runner.FlightTask(
        episodes=data_episodes.read_split(data_episodes.SELECT_NAME),
        spec=rld_adapter.teacher_spec("ppo"),
        cfgs=rld_adapter.load_eval_configs(),
        tags=runner.RowTags(arm="ppo"),
    )
    chunks = runner.map_tasks(_record_chunk, runner.split_task(task, settings.chunk), workers)
    windows = [w for chunk in chunks for w in chunk]
    rng = np.random.default_rng(settings.draw_seed)
    pick = np.sort(rng.choice(len(windows), size=settings.n_inputs, replace=False))
    images, proprio = zip(*(windows[i] for i in pick), strict=True)
    return np.stack(images), np.stack(proprio)


@dataclass(frozen=True)
class Reference:
    """Inputs and torch fp32 CPU outputs, one input at a time."""

    images: Array  # [N, To, H, W, 3]
    proprio: Array  # [N, To, D]
    noise: Array  # [N, Tp, 3]: initial noise of dp
    timesteps: Array  # [K]
    action: Array  # [N, 3]: bc_dagger
    cond: Array  # [N, 256]: dp's image features
    x: Array  # [K, N, Tp, 3]: dp's sample before each denoising step
    eps: Array  # [K, N, Tp, 3]: predicted noise

    def save(self, path: Path) -> None:
        """Write as ``.npz``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path: Path) -> Reference:
        """Read an ``.npz`` written by :meth:`save`."""
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files})


def compute_reference(
    nets: Mapping[str, Net], images: Array, proprio: Array, settings: BenchSettings
) -> Reference:
    """Run both policies in torch on the CPU, single-threaded, batch 1."""
    torch.set_num_threads(1)
    bc, dp = nets["bc_dagger"], nets["dp"]
    assert isinstance(dp, DiffusionPolicyNet)
    n, shape = len(images), (dp.cfg.horizon, dp.cfg.action_dim)
    seed = settings.arm_seeds["dp"]
    noise = initial_noise([(seed, settings.noise_episode_key, i) for i in range(n)], *shape)
    sched = dp.ddim(settings.dp_k)
    action, cond, xs, eps = [], [], [], []
    with torch.inference_mode():
        for i in range(n):
            window = torch.from_numpy(images[i : i + 1]), torch.from_numpy(proprio[i : i + 1])
            action.append(bc(*window)[0].numpy())
            c = dp.encoder(*window)
            cond.append(c[0].numpy())
            steps: list[tuple[Array, Array]] = []

            def eps_fn(
                x: torch.Tensor,
                k: torch.Tensor,
                c: torch.Tensor = c,
                steps: list[tuple[Array, Array]] = steps,
            ) -> torch.Tensor:
                e = dp.predict_noise(x, k, c)
                steps.append((x[0].numpy().copy(), e[0].numpy().copy()))
                return e

            ddim_sample(eps_fn, noise[i : i + 1], sched)
            xs.append([s[0] for s in steps])
            eps.append([s[1] for s in steps])
    return Reference(
        images=images,
        proprio=proprio,
        noise=noise.numpy(),
        timesteps=np.asarray([int(t) for t in sched.timesteps], np.int64),
        action=np.asarray(action, np.float32),
        cond=np.asarray(cond, np.float32),
        x=np.asarray(xs, np.float32).swapaxes(0, 1),
        eps=np.asarray(eps, np.float32).swapaxes(0, 1),
    )


def open_loop(backend: Backend, ref: Reference) -> dict[str, float]:
    """Largest absolute difference from the reference: ``bc_dagger`` action, ``dp`` noise."""
    worst = {"bc_dagger": 0.0, "dp": 0.0}

    def compare(arm: str, got: Array, want: Array) -> None:
        gap = float(np.max(np.abs(got.astype(np.float64) - want)))
        worst[arm] = max(worst[arm], gap)

    for i in range(len(ref.images)):
        window = ref.images[i : i + 1], ref.proprio[i : i + 1]
        compare("bc_dagger", backend.call("bc", *window), ref.action[i])
        cond = backend.call("encoder", *window)
        for s, t in enumerate(ref.timesteps):
            step = np.asarray([t], np.int64)
            eps = backend.call("step", ref.x[s, i : i + 1], step, cond)
            compare("dp", eps, ref.eps[s, i])
    return worst


class ProviderBCStudent(VisionStudentBase):
    """``bc_dagger`` on a provider."""

    def __init__(self, backend: Backend, net: Any) -> None:
        self.backend = backend
        self.cfg = net.encoder.cfg
        self.device = torch.device("cpu")

    def _reset_episode(self, seed: int) -> None:
        del seed

    def act_vision(self, image_stack: Array, proprio: Array) -> NDArray[np.float32]:
        """Return the action for one window."""
        img, prop = self._check_window(image_stack, proprio)
        return self.backend.call("bc", img[None], prop[None])[0]


class ProviderDPStudent(ChunkedDiffusionStudent):
    """``dp`` on a provider, with the usual chunk execution and noise keys."""

    def __init__(self, backend: Backend, net: DiffusionPolicyNet, run_seed: int, k: int) -> None:
        super().__init__(
            run_seed, net.cfg.chunk, net.cfg.num_train_timesteps, num_inference_steps=k
        )
        self.backend = backend
        self.cfg = net.encoder.cfg
        self.noise_shape = (net.cfg.horizon, net.cfg.action_dim)
        self.device = torch.device("cpu")

    def sample_batch(
        self,
        images: Array,
        proprio: Array,
        seeds: Sequence[SeedTuple],
        num_inference_steps: int | None = None,
    ) -> NDArray[np.float32]:
        """Return one chunk per row."""
        del num_inference_steps
        noise = initial_noise(seeds, *self.noise_shape).numpy()
        return self.backend.dp_e2e(images, proprio, noise)


def provider_policy(
    weights: Path, provider: str, graph_dir: Path, k: int, cfgs: rld_adapter.EvalConfigs
) -> ProviderBCStudent | ProviderDPStudent:
    """Build an exported arm's student on a provider (picklable ``PolicySpec.build``)."""
    del cfgs
    ckpt = read_checkpoint(weights)
    net = load_ema_net(ckpt).eval()
    backend = make_backend(provider, {str(ckpt["arm"]): net}, graph_dir)
    if isinstance(net, DiffusionPolicyNet):
        return ProviderDPStudent(backend, net, int(ckpt["run_seed"]), k)
    return ProviderBCStudent(backend, net)


def fly_select(
    weights: Path, provider: str, graph_dir: Path, settings: BenchSettings
) -> list[dict[str, Any]]:
    """Fly one arm on the select episodes with one provider."""
    task = flight_task(weights, data_episodes.read_split(data_episodes.SELECT_NAME))
    if provider != REFERENCE:
        build = functools.partial(provider_policy, weights, provider, graph_dir, settings.dp_k)
        spec = rld_adapter.callable_spec(task.spec.method, build, run_seed=task.spec.run_seed)
        task = replace(task, spec=spec)
    workers = settings.workers_gpu if is_gpu(provider) else settings.workers_cpu
    return runner.run_task(task, workers=workers, chunk=settings.chunk)


def count_flips(
    rows: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Outcome changes against the reference flight, and the outcome counts."""
    pairs = list(zip(rows, reference, strict=True))
    return {
        "n": len(rows),
        "flips": sum(r["outcome"] != f["outcome"] for r, f in pairs),
        "success": sum(r["outcome"] == "success" for r in rows),
        "outcomes": ";".join(
            f"{k}={v}" for k, v in sorted(Counter(str(r["outcome"]) for r in rows).items())
        ),
    }
