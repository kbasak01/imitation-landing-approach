"""ONNX export of ``bc_dagger`` and ``dp``.

``dp`` becomes three graphs: the image encoder, one denoising step, and the ten DDIM steps
unrolled. The initial noise is an input, so no graph holds a random op.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import onnx
import torch
from torch import nn

from ila.deploy.settings import BenchSettings
from ila.policies.bc import BCNet
from ila.policies.dp.policy import DiffusionPolicyNet, ddim_sample, ddim_scheduler
from ila.policies.encoder import EncoderConfig
from ila.policies.registry import Net

GRAPH_FILES: Final[Mapping[str, str]] = {
    "bc": "bc_dagger.onnx",
    "encoder": "dp_encoder.onnx",
    "step": "dp_denoise_step.onnx",
    "unrolled": "dp_K10.onnx",
}

# Graph -> (input names, output name).
GRAPH_IO: Final[Mapping[str, tuple[tuple[str, ...], str]]] = {
    "bc": (("images", "proprio"), "action"),
    "encoder": (("images", "proprio"), "global_cond"),
    "step": (("sample", "timestep", "global_cond"), "eps"),
    "unrolled": (("global_cond", "noise"), "chunk"),
}


class UnrolledDDIM(nn.Module):
    """``(global_cond, noise) -> chunk``: K DDIM steps with precomputed coefficients."""

    coeffs: torch.Tensor
    steps: torch.Tensor

    def __init__(self, net: DiffusionPolicyNet, num_inference_steps: int) -> None:
        """Take the coefficients from the policy's scheduler."""
        super().__init__()
        self.unet = net.unet
        sched = ddim_scheduler(net.cfg, int(num_inference_steps))
        n_train = int(sched.config.num_train_timesteps)
        self.timesteps = tuple(int(t) for t in sched.timesteps)
        coeffs = []
        for t in self.timesteps:
            prev = t - n_train // int(sched.num_inference_steps)
            a_t = sched.alphas_cumprod[t]
            a_prev = sched.alphas_cumprod[prev] if prev >= 0 else sched.final_alpha_cumprod
            coeffs.append(
                torch.stack([(1 - a_t) ** 0.5, a_t**0.5, a_prev**0.5, (1 - a_prev) ** 0.5])
            )
        self.register_buffer("coeffs", torch.stack(coeffs).to(torch.float32))
        self.register_buffer("steps", torch.tensor(self.timesteps, dtype=torch.long))
        self.clip_range = float(sched.config.clip_sample_range)
        self.clip_sample = bool(sched.config.clip_sample)

    def forward(self, global_cond: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Denoise ``noise [B, Tp, 3]`` into an action chunk."""
        x = noise.to(torch.float32)
        for i in range(len(self.timesteps)):
            eps = self.unet(x, self.steps[i : i + 1].expand(x.shape[0]), global_cond)
            c = self.coeffs[i]
            x0 = (x - c[0] * eps) / c[1]
            if self.clip_sample:
                x0 = x0.clamp(-self.clip_range, self.clip_range)
            x = c[2] * x0 + c[3] * eps
        return x.clamp(-1.0, 1.0)


def graph_modules(nets: Mapping[str, Net], k: int) -> dict[str, nn.Module]:
    """The torch module behind each graph, for the arms given."""
    out: dict[str, nn.Module] = {}
    if "bc_dagger" in nets:
        out["bc"] = nets["bc_dagger"]
    if "dp" in nets:
        dp = nets["dp"]
        assert isinstance(dp, DiffusionPolicyNet)
        out |= {"encoder": dp.encoder, "step": dp.unet, "unrolled": UnrolledDDIM(dp, k)}
    return {key: module.eval() for key, module in out.items()}


def graph_path(out_dir: Path, key: str, precision: str) -> Path:
    """File of a graph (``*_fp16.onnx`` for fp16)."""
    name = GRAPH_FILES[key]
    return Path(out_dir) / (name if precision == "fp32" else name.replace(".onnx", "_fp16.onnx"))


def _example_inputs(cfg: EncoderConfig, key: str, horizon: int) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (1, cfg.n_obs_steps, cfg.input_px, cfg.input_px, 3), generator=g)
    proprio = torch.randn((1, cfg.n_obs_steps, cfg.proprio_dim), generator=g)
    cond = torch.randn((1, cfg.feature_dim), generator=g)
    sample = torch.randn((1, horizon, 3), generator=g)
    if key in ("bc", "encoder"):
        return images.to(torch.uint8), proprio
    if key == "step":
        return sample, torch.full((1,), 99, dtype=torch.long), cond
    return cond, sample


def _finish(path: Path) -> None:
    """Check a graph and store symbolic shapes, which the TensorRT provider needs."""
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    model = SymbolicShapeInference.infer_shapes(onnx.load(str(path)), auto_merge=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export_graph(
    module: nn.Module, example: tuple[torch.Tensor, ...], key: str, path: Path, opset: int
) -> None:
    """Export one module with a dynamic batch axis."""
    inputs, output = GRAPH_IO[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            module.eval(),
            example,
            str(path),
            input_names=list(inputs),
            output_names=[output],
            opset_version=opset,
            dynamic_axes={n: {0: "batch"} for n in (*inputs, output)},
            do_constant_folding=True,
            dynamo=False,
        )
    _finish(path)


def to_fp16(src: Path, dst: Path) -> None:
    """Convert an fp32 graph to fp16; inputs and outputs keep their types."""
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    half: Any = OnnxModel(convert_float_to_float16(onnx.load(str(src)), keep_io_types=True))
    # The converter appends its input casts after their consumers.
    half.topological_sort()
    onnx.save(half.model, str(dst))
    _finish(dst)


def export_all(nets: Mapping[str, Net], settings: BenchSettings, out_dir: Path) -> list[Path]:
    """Export every graph in every precision."""
    dp, bc = nets["dp"], nets["bc_dagger"]
    assert isinstance(dp, DiffusionPolicyNet) and isinstance(bc, BCNet)
    modules = graph_modules(nets, settings.dp_k)
    _check_unrolled(dp, modules["unrolled"], settings.dp_k)
    written = []
    for key, module in modules.items():
        cfg = bc.encoder.cfg if key == "bc" else dp.encoder.cfg
        fp32 = graph_path(out_dir, key, "fp32")
        export_graph(module, _example_inputs(cfg, key, dp.cfg.horizon), key, fp32, settings.opset)
        written.append(fp32)
        if "fp16" in settings.precisions:
            to_fp16(fp32, graph_path(out_dir, key, "fp16"))
            written.append(graph_path(out_dir, key, "fp16"))
    return written


def _check_unrolled(net: DiffusionPolicyNet, unrolled: nn.Module, k: int) -> None:
    """Check the unrolled sampler against :func:`ddim_sample` on random inputs."""
    g = torch.Generator().manual_seed(1)
    cond = torch.randn((4, net.encoder.cfg.feature_dim), generator=g)
    noise = torch.randn((4, net.cfg.horizon, net.cfg.action_dim), generator=g)
    with torch.inference_mode():
        want = ddim_sample(lambda x, kk: net.predict_noise(x, kk, cond), noise, net.ddim(k))
        gap = float((unrolled(cond, noise) - want).abs().max())
    if gap > 1e-6:
        raise RuntimeError(f"unrolled DDIM differs from the sampler by {gap:.3g}")
