"""Closed-loop flights with rendered frames, one row per episode.

Every control step renders the frame after the physics step returns, so the frame and the
observation describe the same state. Policies run on the CPU, one episode at a time, which makes
the rows independent of the number of workers.
"""

from __future__ import annotations

import csv
import io
import multiprocessing as mp
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from ila import rld_adapter
from ila.obs.split import ModularInput, ObsContract, StudentInput, load_contract
from ila.policies.dp import chunking
from ila.render import scene as render_scene
from ila.render.camera import Frame
from ila.render.config import load_render_config

type RenderMode = Literal["off", "full"]

DEFAULT_WORKERS: Final[int] = 24
DEFAULT_CHUNK: Final[int] = 10


@dataclass(frozen=True)
class RowTags:
    """Columns that say which policy flew and how."""

    arm: str
    teacher: str = ""
    student_seed: int | None = None
    Ta: int | None = None
    K: int | None = None
    ensemble: bool | None = None
    latency_steps: int = 0


@dataclass(frozen=True)
class FlightTask:
    """One policy on an ordered list of episodes, rendered one way (picklable)."""

    episodes: Sequence[rld_adapter.ListedEpisode]
    spec: rld_adapter.PolicySpec
    cfgs: rld_adapter.EvalConfigs
    tags: RowTags
    render: RenderMode = "full"
    appearance_shift: str | None = None
    contract_variant: str = "default"


class Actor(Protocol):
    """What :func:`fly_chunk` asks for an action."""

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        """Start an episode."""

    def act(self, step: int, obs: NDArray[Any], frame: Frame | None) -> NDArray[np.float64]:
        """Return the normalised action for one control step (before clipping)."""


type ActorFactory = Callable[[rld_adapter.EvalConfigs, ObsContract], Actor]


class TeacherActor:
    """A policy acting on the full observation; frames are ignored."""

    def __init__(self, policy: rld_adapter.EvalPolicy) -> None:
        self.policy = policy

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        """Reset the policy with the episode seed."""
        self.policy.reset(listed.episode_seed, None)

    def act(self, step: int, obs: NDArray[Any], frame: Frame | None) -> NDArray[np.float64]:
        """Return the policy's action."""
        del step, frame
        return np.asarray(self.policy.act(obs), dtype=np.float64)


class StudentWindow:
    """The last ``To`` frames and observations of one episode."""

    def __init__(self, contract: ObsContract) -> None:
        self.contract = contract
        self._history: dict[int, tuple[NDArray[np.uint8], NDArray[Any]]] = {}

    def clear(self) -> None:
        """Forget the previous episode."""
        self._history.clear()

    def push(self, step: int, obs: NDArray[Any], frame: Frame | None) -> StudentInput:
        """Add step ``step`` and return the student input for it."""
        return self.contract.student_input(*self._advance(step, obs, frame))

    def push_modular(self, step: int, obs: NDArray[Any], frame: Frame | None) -> ModularInput:
        """Add step ``step`` and return the ``modular`` input for it."""
        return self.contract.modular_input(*self._advance(step, obs, frame))

    def _advance(
        self, step: int, obs: NDArray[Any], frame: Frame | None
    ) -> tuple[NDArray[np.uint8], NDArray[Any]]:
        if frame is None:
            raise ValueError("a student needs frames: render mode must be 'full'")
        if step != max(self._history, default=-1) + 1:
            raise ValueError(f"steps must be pushed in order, got {step}")
        self._history[step] = (frame.rgb, np.array(obs, copy=True))
        window = chunking.obs_window_steps(step, self.contract.n_obs_steps)
        self._history = {s: v for s, v in self._history.items() if s >= window[0]}
        images, observations = zip(*(self._history[s] for s in window), strict=True)
        return np.stack(images), np.stack(observations)


class StudentActor:
    """A vision student acting on its observation window."""

    def __init__(self, policy: Any, contract: ObsContract) -> None:
        self.policy = policy
        self.window = StudentWindow(contract)
        self.modular = hasattr(policy, "act_modular")

    def begin(self, listed: rld_adapter.ListedEpisode) -> None:
        """Reset the window and the student."""
        self.window.clear()
        self.policy.reset(listed.episode_seed, None)

    def act(self, step: int, obs: NDArray[Any], frame: Frame | None) -> NDArray[np.float64]:
        """Return the student's action."""
        if self.modular:
            action = self.policy.act_modular(self.window.push_modular(step, obs, frame))
        else:
            si = self.window.push(step, obs, frame)
            action = self.policy.act_vision(si.images, si.proprio)
        return np.asarray(action, dtype=np.float64)


def check_start(env: rld_adapter.DeckLandingAviary, listed: rld_adapter.ListedEpisode) -> None:
    """Check that the reset reproduced the listed episode's clock and start position."""
    t0 = float(env.record.t0_model_s)
    position = tuple(float(v) for v in np.asarray(env.pos[0], dtype=np.float64).reshape(3))
    if t0 != listed.t0_model_s or position != listed.init_xyz_m:
        raise rld_adapter.EpisodeListMismatchError(
            f"{listed.regime}/{listed.ss}/{listed.index}: reset gave t0 {t0}, start {position}; "
            f"listed {listed.t0_model_s}, {listed.init_xyz_m}"
        )


def episode_row(
    listed: rld_adapter.ListedEpisode,
    spec: rld_adapter.PolicySpec,
    tags: RowTags,
    env: rld_adapter.DeckLandingAviary,
    actions: Sequence[NDArray[np.float64]],
    td_quiescent: bool | float,
) -> dict[str, Any]:
    """Flatten one finished episode into a row (metres, seconds, m/s at model scale)."""
    nan = float("nan")
    record = {k: nan if v is None else v for k, v in env.record.as_row().items()}
    contact = env.record.contact_record
    if contact is None:
        record["n_contacts"] = 0
    stack = np.asarray(actions, dtype=np.float64).reshape(-1, rld_adapter.ACTION_DIM)
    jerk = np.linalg.norm(np.diff(stack, axis=0), axis=1)
    return {
        **{name: getattr(listed, name) for name in rld_adapter.LIST_ROW_COLUMNS},
        "method": spec.method,
        "privileged": spec.privileged,
        "run_seed": spec.run_seed,
        **record,
        "detectors_disagree": env.record.detectors_disagree(
            env.success.detector_disagreement_window_s
        ),
        "closing_speed_world_z_m_s": (
            nan if contact is None else float(contact.closing_speed_world_z_m_s)
        ),
        "time_to_touchdown_s": nan if contact is None else float(contact.t_episode_s),
        "effort_mean_sq": float(np.mean(np.sum(stack * stack, axis=1))),
        "action_jerk_mean": float(np.mean(jerk)) if jerk.size else nan,
        "td_in_quiescent_window": td_quiescent,
        **vars(tags),
    }


def fly_chunk(
    task: FlightTask,
    make_actor: ActorFactory,
    *,
    on_env: Callable[[rld_adapter.DeckLandingAviary], None] | None = None,
) -> list[dict[str, Any]]:
    """Fly a task's episodes in one environment with one actor.

    ``on_env`` receives the environment once it is built (the GIF recorder films it).
    """
    if not task.episodes:
        return []
    spec, cfgs = task.spec, task.cfgs
    contract = load_contract(variant=task.contract_variant)
    render_cfg = load_render_config(appearance_shift=task.appearance_shift)
    max_steps = int(round(cfgs.landing.total_len_s * cfgs.landing.ctrl_freq_hz)) + 1
    rule = rld_adapter.touchdown_rule(cfgs)
    stride = int(cfgs.landing.pyb_steps_per_ctrl)
    rows: list[dict[str, Any]] = []
    env = rld_adapter.make_env(cfgs, task.episodes[0])
    if on_env is not None:
        on_env(env)
    try:
        actor = make_actor(cfgs, contract)
        for listed in task.episodes:
            rld_adapter.set_motion(env, cfgs, listed)
            obs, _ = env.reset(seed=listed.episode_seed)
            check_start(env, listed)
            scene = render_scene.attach(env, render_cfg) if task.render == "full" else None
            frame = None if scene is None else scene.render()
            actor.begin(listed)
            actions: list[NDArray[np.float64]] = []
            for k in range(max_steps):
                action = actor.act(k, obs, frame)
                if action.shape != (rld_adapter.ACTION_DIM,) or not np.all(np.isfinite(action)):
                    raise ValueError(f"{spec.method}: bad action {action!r}")
                actions.append(np.clip(action, -1.0, 1.0))
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
                frame = None if scene is None else scene.render()
            contact = env.record.contact_record
            quiescent = rld_adapter.td_in_quiescent_window(
                rld_adapter.PrivilegedContext.from_env(env),
                rule,
                None if contact is None else float(contact.t_episode_s),
                stride,
            )
            rows.append(episode_row(listed, spec, task.tags, env, actions, quiescent))
    finally:
        env.close()
    return rows


def policy_actor(spec: rld_adapter.PolicySpec) -> ActorFactory:
    """Return a factory that builds the spec's policy and wraps it as an actor."""

    def make(cfgs: rld_adapter.EvalConfigs, contract: ObsContract) -> Actor:
        policy = spec.build(cfgs)
        if hasattr(policy, "act_vision"):
            return StudentActor(policy, contract)
        return TeacherActor(policy)

    return make


def run_chunk(task: FlightTask) -> list[dict[str, Any]]:
    """Fly one chunk with the policy its spec builds."""
    return fly_chunk(task, policy_actor(task.spec))


def init_worker() -> None:
    """Pin torch to one thread in a worker process."""
    import torch

    torch.set_num_threads(1)


def map_tasks[T, R](fn: Callable[[T], R], tasks: Sequence[T], workers: int) -> Iterator[R]:
    """Yield ``fn(task)`` in task order, from a spawn pool of single-threaded workers."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if workers <= 1 or len(tasks) <= 1:
        init_worker()
        yield from map(fn, tasks)
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(tasks)), initializer=init_worker) as pool:
        yield from pool.imap(fn, tasks, chunksize=1)


def split_task(task: FlightTask, chunk: int) -> list[FlightTask]:
    """Cut a task into contiguous chunks of ``chunk`` episodes."""
    eps = task.episodes
    return [replace(task, episodes=eps[i : i + chunk]) for i in range(0, len(eps), chunk)]


def run_task(
    task: FlightTask, *, workers: int = DEFAULT_WORKERS, chunk: int = DEFAULT_CHUNK
) -> list[dict[str, Any]]:
    """Fly a task in parallel; rows come back in episode order."""
    results = map_tasks(run_chunk, split_task(task, chunk), workers)
    return [row for rows in results for row in rows]


def rows_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Serialise rows with full float precision; ``None`` becomes an empty cell."""

    def cell(value: Any) -> Any:
        if value is None:
            return ""
        return repr(float(value)) if isinstance(value, float) else value

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(rows[0])
    writer.writerows([cell(v) for v in row.values()] for row in rows)
    return buffer.getvalue()
