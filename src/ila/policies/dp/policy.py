"""Diffusion Policy student: conditioning, DDIM sampling, chunk execution."""

from __future__ import annotations

import hashlib
import struct
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import torch
from diffusers import DDIMScheduler as _DiffusersDDIM
from diffusers import DDPMScheduler as _DiffusersDDPM
from numpy.typing import NDArray
from torch import nn

from ila.policies.dp import chunking
from ila.policies.dp.unet1d import ConditionalUnet1D, UNetConfig
from ila.policies.encoder import EncoderConfig, VisionEncoder, VisionStudentBase

# ``(run_seed, episode_seed, step)``: the key of one replanning call's noise.
SeedTuple = tuple[int, int, int]

# An epsilon network ``(x_k float32[B, ...], k int64[B]) -> eps_hat float32[B, ...]`` (the
# observation conditioning already bound).
type EpsFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

_SEED_STRUCT: Final[struct.Struct] = struct.Struct("<qqq")

# diffusers is only partially typed, so its schedulers are held as ``Any``.
_DDIM: Any = _DiffusersDDIM
_DDPM: Any = _DiffusersDDPM

_TIMESTEP_SPACINGS: Final[tuple[str, ...]] = ("trailing", "leading", "linspace")


def noise_seed(run_seed: int, episode_seed: int, step: int) -> int:
    """Return the 64-bit generator seed for one replanning call."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    digest = hashlib.blake2b(
        _SEED_STRUCT.pack(int(run_seed), int(episode_seed), int(step)), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


def initial_noise(seeds: Sequence[SeedTuple], horizon: int, action_dim: int) -> torch.Tensor:
    """Draw the DDIM initial noise for each slot from its own CPU generator."""
    rows = []
    for run_seed, episode_seed, step in seeds:
        g = torch.Generator(device="cpu")
        g.manual_seed(noise_seed(run_seed, episode_seed, step))
        rows.append(torch.randn((horizon, action_dim), generator=g, dtype=torch.float32))
    if not rows:
        return torch.zeros((0, horizon, action_dim), dtype=torch.float32)
    return torch.stack(rows)


@dataclass(frozen=True)
class DPConfig:
    """Diffusion Policy architecture and sampler (``configs/train/dp.yaml``)."""

    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    action_dim: int = 3
    unet: UNetConfig = field(default_factory=UNetConfig)
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    num_inference_steps: int = 10
    timestep_spacing: str = "trailing"

    def __post_init__(self) -> None:
        """Validate."""
        chunking.ChunkSpec(self.n_obs_steps, self.horizon, self.n_action_steps)
        if self.horizon % self.unet.downsample_factor:
            raise ValueError(
                f"Tp={self.horizon} must be a multiple of {self.unet.downsample_factor}"
            )
        if self.prediction_type != "epsilon":
            raise ValueError(f"only epsilon prediction is implemented: {self.prediction_type}")
        if self.timestep_spacing not in _TIMESTEP_SPACINGS:
            raise ValueError(
                f"timestep_spacing must be one of {_TIMESTEP_SPACINGS}, "
                f"got {self.timestep_spacing!r}"
            )
        _check_k(self.num_inference_steps, self.num_train_timesteps)

    @classmethod
    def from_mapping(cls, train_cfg: Mapping[str, Any]) -> DPConfig:
        """Build from a parsed ``configs/train/dp*.yaml``."""
        hz = train_cfg["horizons"]
        ns = train_cfg["noise_scheduler"]
        inf = train_cfg["inference"]
        if inf["sampler"] != "ddim" or inf["noise"] != "per_episode_generator":
            raise ValueError(f"unsupported inference block: {dict(inf)}")
        if ns["train"] != "ddpm":
            raise ValueError(f"unsupported training scheduler: {ns['train']!r}")
        return cls(
            n_obs_steps=int(hz["n_obs_steps"]),
            horizon=int(hz["horizon"]),
            n_action_steps=int(hz["n_action_steps"]),
            unet=UNetConfig.from_mapping(train_cfg["unet"]),
            num_train_timesteps=int(ns["num_train_timesteps"]),
            beta_schedule=str(ns["beta_schedule"]),
            prediction_type=str(ns["prediction_type"]),
            clip_sample=bool(ns["clip_sample"]),
            num_inference_steps=int(inf["num_inference_steps"]),
            timestep_spacing=str(inf.get("timestep_spacing", "trailing")),
        )

    @property
    def chunk(self) -> chunking.ChunkSpec:
        """The default ``(To, Tp, Ta)``."""
        return chunking.ChunkSpec(self.n_obs_steps, self.horizon, self.n_action_steps)


def _check_k(k: int, num_train_timesteps: int) -> None:
    if not 1 <= k <= num_train_timesteps:
        raise ValueError(f"K must be in [1, {num_train_timesteps}] (train steps), got {k}")


def ddim_scheduler(cfg: DPConfig, num_inference_steps: int) -> Any:
    """Return a DDIM scheduler with the training betas and ``set_timesteps(K)`` applied."""
    k = int(num_inference_steps)
    _check_k(k, cfg.num_train_timesteps)
    sched = _DDIM(
        num_train_timesteps=cfg.num_train_timesteps,
        beta_schedule=cfg.beta_schedule,
        clip_sample=cfg.clip_sample,
        prediction_type=cfg.prediction_type,
        set_alpha_to_one=True,
        steps_offset=0,
        timestep_spacing=cfg.timestep_spacing,
    )
    sched.set_timesteps(k)
    return sched


def ddpm_scheduler(cfg: DPConfig) -> Any:
    """Return the training DDPM scheduler (betas identical to :func:`ddim_scheduler`'s)."""
    return _DDPM(
        num_train_timesteps=cfg.num_train_timesteps,
        beta_schedule=cfg.beta_schedule,
        clip_sample=cfg.clip_sample,
        prediction_type=cfg.prediction_type,
    )


def ddim_sample(eps_fn: EpsFn, noise: torch.Tensor, scheduler: Any) -> torch.Tensor:
    """Denoise ``noise`` with DDIM (eta = 0; deterministic given the noise), clip to [-1, 1]."""
    b = noise.shape[0]
    x = noise.to(dtype=torch.float32)
    for k in scheduler.timesteps:
        kk = torch.full((b,), int(k), dtype=torch.long, device=x.device)
        eps = eps_fn(x, kk)
        x = scheduler.step(eps, int(k), x, eta=0.0).prev_sample
    return x.clamp(-1.0, 1.0)


class DiffusionPolicyNet(nn.Module):
    """Encoder + noise-prediction U-Net, with a DDIM sampler taking explicit noise."""

    def __init__(self, encoder_cfg: EncoderConfig, cfg: DPConfig) -> None:
        """Build the networks."""
        super().__init__()
        if encoder_cfg.n_obs_steps != cfg.n_obs_steps:
            raise ValueError(
                f"encoder To={encoder_cfg.n_obs_steps} differs from DP To={cfg.n_obs_steps}"
            )
        self.cfg = cfg
        self.encoder = VisionEncoder(encoder_cfg)
        self.unet = ConditionalUnet1D(cfg.action_dim, encoder_cfg.feature_dim, cfg.unet)
        self._ddim: dict[int, Any] = {}
        self._ddpm: Any = None

    def ddim(self, num_inference_steps: int) -> Any:
        """Return a DDIM scheduler with ``set_timesteps(K)`` applied (cached per ``K``)."""
        k = int(num_inference_steps)
        _check_k(k, self.cfg.num_train_timesteps)
        if k not in self._ddim:
            self._ddim[k] = ddim_scheduler(self.cfg, k)
        return self._ddim[k]

    def ddpm(self) -> Any:
        """Return the training DDPM scheduler (betas identical to :meth:`ddim`'s; cached)."""
        if self._ddpm is None:
            self._ddpm = ddpm_scheduler(self.cfg)
        return self._ddpm

    def predict_noise(
        self, sample: torch.Tensor, timestep: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Return epsilon-hat for ``(B, Tp, A)`` noisy actions at diffusion step(s) ``k``."""
        eps: torch.Tensor = self.unet(sample, timestep, cond)
        return eps

    def sample(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        noise: torch.Tensor,
        num_inference_steps: int,
    ) -> torch.Tensor:
        """Denoise ``noise`` into an action chunk (DDIM, eta = 0, deterministic given noise)."""
        b = images.shape[0]
        if noise.shape != (b, self.cfg.horizon, self.cfg.action_dim):
            raise ValueError(
                f"noise must be [{b}, {self.cfg.horizon}, {self.cfg.action_dim}], "
                f"got {tuple(noise.shape)}"
            )
        sched = self.ddim(num_inference_steps)
        cond = self.encoder(images, proprio)

        def eps_fn(x: torch.Tensor, kk: torch.Tensor) -> torch.Tensor:
            return self.predict_noise(x, kk, cond)

        return ddim_sample(eps_fn, noise.to(device=cond.device, dtype=torch.float32), sched)


def ddpm_loss(
    net: DiffusionPolicyNet,
    images: torch.Tensor,
    proprio: torch.Tensor,
    target: torch.Tensor,
    noise: torch.Tensor,
    timestep: torch.Tensor,
    crop_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return the per-sample epsilon-prediction DDPM loss."""
    cfg = net.cfg
    b = images.shape[0]
    shape = (b, cfg.horizon, cfg.action_dim)
    if tuple(target.shape) != shape or tuple(noise.shape) != shape:
        raise ValueError(f"target/noise must be {shape}, got {target.shape}, {noise.shape}")
    if tuple(timestep.shape) != (b,):
        raise ValueError(f"timestep must be [{b}], got {tuple(timestep.shape)}")
    if int(timestep.min()) < 0 or int(timestep.max()) >= cfg.num_train_timesteps:
        raise ValueError(f"timestep outside [0, {cfg.num_train_timesteps})")
    target32 = target.to(torch.float32)
    noise32 = noise.to(device=target32.device, dtype=torch.float32)
    noisy = net.ddpm().add_noise(target32, noise32, timestep)
    cond = net.encoder(images, proprio, crop_generator)
    eps = net.predict_noise(noisy, timestep, cond)
    per: torch.Tensor = ((eps.to(torch.float32) - noise32) ** 2).mean(dim=(1, 2))
    return per


class ChunkedDiffusionStudent(VisionStudentBase):
    """Chunk executor shared by every diffusion student."""

    def __init__(
        self,
        run_seed: int,
        chunk: chunking.ChunkSpec,
        num_train_timesteps: int,
        *,
        n_action_steps: int | None = None,
        num_inference_steps: int,
        temporal_ensembling: bool = False,
    ) -> None:
        """Set the schedule and clear the episode state."""
        self.run_seed = int(run_seed)
        ta = chunk.n_action_steps if n_action_steps is None else int(n_action_steps)
        self.chunk_spec = chunk.with_action_steps(ta)
        _check_k(int(num_inference_steps), num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.temporal_ensembling = bool(temporal_ensembling)
        self._episode_seed: int | None = None
        self._t = 0
        self._queue: deque[NDArray[np.float32]] = deque()
        self._chunks: dict[int, NDArray[np.float32]] = {}

    def _reset_episode(self, seed: int) -> None:
        """Start an episode: step counter 0, empty chunk queue and ensemble buffer."""
        self._episode_seed = seed
        self._t = 0
        self._queue.clear()
        self._chunks.clear()

    def sample_batch(
        self,
        images: NDArray[np.uint8],
        proprio: NDArray[np.float32],
        seeds: Sequence[SeedTuple],
        num_inference_steps: int | None = None,
    ) -> NDArray[np.float32]:
        """One full chunk per slot, slot ``i``'s noise keyed ``seeds[i]`` (subclass)."""
        raise NotImplementedError

    def act_vision(
        self, image_stack: NDArray[np.uint8], proprio: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Return the action for step ``t`` of the current episode (CPU single-sample path)."""
        if self._episode_seed is None:
            raise RuntimeError("call reset(seed) before act_vision")
        img, prop = self._check_window(image_stack, proprio)
        spec = self.chunk_spec
        key = (self.run_seed, self._episode_seed, self._t)
        if self.temporal_ensembling:
            sources = chunking.ensemble_sources(
                self._t, spec.n_obs_steps, spec.horizon, spec.n_action_steps
            )
            action = self._ensembled(img, prop, key, sources)
        else:
            if chunking.is_replan_step(self._t, spec.n_action_steps):
                chunk = self.sample_batch(img[None], prop[None], [key])[0]
                self._queue.clear()
                self._queue.extend(chunk[spec.executed])
            action = self._queue.popleft().copy()
        self._t += 1
        return action

    def _ensembled(
        self,
        img: NDArray[np.uint8],
        prop: NDArray[np.float32],
        key: SeedTuple,
        sources: tuple[tuple[int, int], ...],
    ) -> NDArray[np.float32]:
        """Plan this step's chunk and mix the ensemble's predictions."""
        self._chunks[sources[-1][0]] = self.sample_batch(img[None], prop[None], [key])[0]
        for s in [s for s in self._chunks if s < sources[0][0]]:
            del self._chunks[s]
        weights = chunking.ensemble_weights(len(sources))
        preds = np.stack([self._chunks[s][j] for s, j in sources]).astype(np.float64)
        action: NDArray[np.float32] = (weights[:, None] * preds).sum(axis=0).astype(np.float32)
        return action


class DPStudent(ChunkedDiffusionStudent):
    """A :class:`DiffusionPolicyNet` as a closed-loop policy."""

    def __init__(
        self,
        net: DiffusionPolicyNet,
        run_seed: int,
        device: torch.device | str = "cpu",
        *,
        n_action_steps: int | None = None,
        num_inference_steps: int | None = None,
        temporal_ensembling: bool = False,
    ) -> None:
        """Wrap a network for closed-loop evaluation."""
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.cfg = net.encoder.cfg
        self.dp_cfg = net.cfg
        k = self.dp_cfg.num_inference_steps if num_inference_steps is None else num_inference_steps
        super().__init__(
            run_seed,
            self.dp_cfg.chunk,
            self.dp_cfg.num_train_timesteps,
            n_action_steps=n_action_steps,
            num_inference_steps=int(k),
            temporal_ensembling=temporal_ensembling,
        )

    def sample_batch(
        self,
        images: NDArray[np.uint8],
        proprio: NDArray[np.float32],
        seeds: Sequence[SeedTuple],
        num_inference_steps: int | None = None,
    ) -> NDArray[np.float32]:
        """Batched entry point for a GPU server: one full chunk per slot."""
        img = np.asarray(images)
        if len(seeds) != img.shape[0]:
            raise ValueError(f"{len(seeds)} seed tuples for a batch of {img.shape[0]}")
        k = self.num_inference_steps if num_inference_steps is None else int(num_inference_steps)
        noise = initial_noise(seeds, self.dp_cfg.horizon, self.dp_cfg.action_dim)
        img_t, prop_t = self._to_device(img, np.asarray(proprio, np.float32))
        with torch.inference_mode():
            out = self.net.sample(img_t, prop_t, noise, k)
        chunks: NDArray[np.float32] = out.cpu().numpy().astype(np.float32)
        return chunks
