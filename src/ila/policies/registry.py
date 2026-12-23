"""Arm name -> config, network and closed-loop student."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final, Literal

import torch
import yaml
from torch import nn

from ila.policies.bc import BCHeadConfig, BCNet, BCStudent
from ila.policies.dp.policy import DiffusionPolicyNet, DPConfig, DPStudent
from ila.policies.encoder import EncoderConfig
from ila.policies.modular import ModularEstimator, ModularHeadConfig, ModularStudent
from ila.policies.state_mlp import StateMLP, StateMLPConfig, StateMLPStudent

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CAMERA_CONFIG: Final[Path] = REPO_ROOT / "configs" / "render" / "camera.yaml"
TRAIN_CONFIGS: Final[Path] = REPO_ROOT / "configs" / "train"

CHECKPOINT_FORMAT: Final[str] = "ila-ckpt/1"

type Kind = Literal["bc", "dp", "state", "modular"]
type Net = BCNet | DiffusionPolicyNet | StateMLP | ModularEstimator
type Student = BCStudent | DPStudent | StateMLPStudent | ModularStudent


def config_path(arm: str) -> Path:
    """Path of an arm's train YAML (``configs/train`` or its ``ablations`` folder)."""
    for path in (TRAIN_CONFIGS / f"{arm}.yaml", TRAIN_CONFIGS / "ablations" / f"{arm}.yaml"):
        if path.is_file():
            return path
    raise ValueError(f"unknown arm {arm!r}")


def load_train_yaml(path: Path) -> dict[str, Any]:
    """Parse a train YAML; its top-level keys replace those of its ``base`` file."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = raw.pop("base", None)
    return raw if base is None else {**load_train_yaml(path.parent / str(base)), **raw}


def network_kind(train_cfg: Mapping[str, Any]) -> Kind:
    """Which network a train config describes."""
    if "horizons" in train_cfg:
        return "dp"
    if "estimator_head" in train_cfg:
        return "modular"
    return "state" if train_cfg["data"].get("input") == "teacher_obs" else "bc"


def encoder_config(train_cfg: Mapping[str, Any], obs_variant: str = "default") -> EncoderConfig:
    """Return the shared encoder config for an arm."""
    from ila.obs.split import load_contract  # lazy: imports the simulator

    contract = load_contract(variant=obs_variant)
    camera: Mapping[str, Any] = yaml.safe_load(CAMERA_CONFIG.read_text(encoding="utf-8"))
    return EncoderConfig.from_mappings(
        train_cfg, camera, proprio_dim=contract.proprio_dim, n_obs_steps=contract.n_obs_steps
    )


def _seeded_cpu_init[M: nn.Module](seed: int, make: Callable[[], M]) -> M:
    """Construct ``make()`` on the CPU under ``manual_seed(seed)``, caller's RNG untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return make()


def build_net_from_config(
    kind: Kind, train_cfg: Mapping[str, Any], seed: int, obs_variant: str = "default"
) -> Net:
    """Build a network from a train config with seeded random initialisation, on the CPU."""
    if kind == "state":
        from ila.obs.split import load_contract

        state_cfg = StateMLPConfig.from_mapping(train_cfg, load_contract().obs_dim)
        return _seeded_cpu_init(seed, lambda: StateMLP(state_cfg))
    enc = encoder_config(train_cfg, obs_variant)
    if kind == "modular":
        mod_head = ModularHeadConfig.from_mapping(train_cfg)
        return _seeded_cpu_init(seed, lambda: ModularEstimator(enc, mod_head))
    if kind == "bc":
        head = BCHeadConfig.from_mapping(train_cfg)
        return _seeded_cpu_init(seed, lambda: BCNet(enc, head))
    dp_cfg = DPConfig.from_mapping(train_cfg)
    return _seeded_cpu_init(seed, lambda: DiffusionPolicyNet(enc, dp_cfg))


def build_net(arm: str, seed: int) -> Net:
    """Build an arm's network with seeded random initialisation, on the CPU."""
    cfg = load_train_yaml(config_path(arm))
    return build_net_from_config(
        network_kind(cfg), cfg, seed, str(cfg.get("obs_variant", "default"))
    )


def wrap_student(
    net: Net,
    run_seed: int,
    device: str | torch.device = "cpu",
    *,
    n_action_steps: int | None = None,
    num_inference_steps: int | None = None,
    temporal_ensembling: bool = False,
) -> Student:
    """Wrap a network as a closed-loop policy; the keyword options apply to ``dp`` only."""
    if isinstance(net, DiffusionPolicyNet):
        return DPStudent(
            net,
            run_seed=run_seed,
            device=device,
            n_action_steps=n_action_steps,
            num_inference_steps=num_inference_steps,
            temporal_ensembling=temporal_ensembling,
        )
    if n_action_steps is not None or num_inference_steps is not None or temporal_ensembling:
        raise ValueError("Ta, K and temporal ensembling apply to diffusion policies only")
    if isinstance(net, ModularEstimator):
        return ModularStudent(net, device)
    if isinstance(net, StateMLP):
        return StateMLPStudent(net, device)
    return BCStudent(net, device)


def read_checkpoint(path: Path) -> dict[str, Any]:
    """Load a training checkpoint onto the CPU and check its format tag."""
    ckpt: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not an {CHECKPOINT_FORMAT} checkpoint")
    return ckpt


def load_ema_net(ckpt: Mapping[str, Any]) -> Net:
    """Build the network of a checkpoint and load its EMA weights."""
    net = build_net_from_config(
        ckpt["kind"], ckpt["config"], int(ckpt["run_seed"]), str(ckpt["obs_variant"])
    )
    net.load_state_dict(ckpt["ema"])
    return net


def load_student(
    path: Path | str,
    device: str | torch.device = "cpu",
    *,
    n_action_steps: int | None = None,
    num_inference_steps: int | None = None,
    temporal_ensembling: bool = False,
) -> Student:
    """Build a trained student from a checkpoint's EMA weights."""
    ckpt = read_checkpoint(Path(path))
    return wrap_student(
        load_ema_net(ckpt),
        int(ckpt["run_seed"]),
        device,
        n_action_steps=n_action_steps,
        num_inference_steps=num_inference_steps,
        temporal_ensembling=temporal_ensembling,
    )
