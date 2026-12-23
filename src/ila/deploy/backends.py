"""The exported policies on one runtime: numpy in, numpy out.

A provider is ``<runtime>_<device>_<precision>``: torch or ONNX Runtime (``ort``) on the CPU, on
CUDA or with TensorRT (``trt``).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from ila.deploy.export import GRAPH_IO, graph_modules, graph_path
from ila.deploy.settings import precision_of
from ila.policies.dp.policy import DiffusionPolicyNet, DPConfig, ddim_sample, ddim_scheduler
from ila.policies.registry import Net

type Array = NDArray[Any]

_ORT_PROVIDERS: Final[Mapping[str, tuple[str, ...]]] = {
    "cpu": ("CPUExecutionProvider",),
    "cuda": ("CUDAExecutionProvider", "CPUExecutionProvider"),
    "trt": ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
}


def disable_tf32() -> None:
    """Turn TF32 off, so that fp32 on the GPU is fp32. Call before the first CUDA use."""
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"  # the only switch TensorRT reads
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def ort_session(path: Path, provider: str, *, threads: int = 1, trt_cache: Path) -> Any:
    """Build an ONNX Runtime session and check that the requested provider really loaded."""
    # Importing tensorrt loads the shared libraries its execution provider needs.
    with contextlib.suppress(ImportError):
        import tensorrt  # noqa: F401
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    names = _ORT_PROVIDERS[provider.split("_")[1]]
    providers: list[Any] = []
    for name in names:
        if name == "CUDAExecutionProvider":
            providers.append((name, {"use_tf32": "0"}))
        elif name == "TensorrtExecutionProvider":
            cache = trt_cache / provider
            cache.mkdir(parents=True, exist_ok=True)
            fp16 = str(precision_of(provider) == "fp16")
            opts = {
                "trt_fp16_enable": fp16,
                "trt_engine_cache_enable": "True",
                "trt_engine_cache_path": str(cache),
                "trt_timing_cache_enable": "True",
                "trt_timing_cache_path": str(cache),
            }
            providers.append((name, opts))
        else:
            providers.append(name)
    session = ort.InferenceSession(str(path), options, providers=providers)
    # ONNX Runtime falls back to the CPU without an error.
    if names[0] not in session.get_providers():
        raise RuntimeError(f"{path.name}: {names[0]} did not load, got {session.get_providers()}")
    return session


class OrtBackend:
    """ONNX Runtime over the exported graphs; sessions are built on first use."""

    def __init__(
        self, provider: str, graph_dir: Path, dp_cfg: DPConfig, *, threads: int = 1
    ) -> None:
        self.provider = provider
        self.graph_dir = Path(graph_dir)
        self.dp_cfg = dp_cfg
        self.threads = int(threads)
        self._sessions: dict[str, Any] = {}
        self._schedulers: dict[int, Any] = {}

    def call(self, key: str, *args: Array) -> NDArray[np.float32]:
        """Run one graph (:data:`GRAPH_IO` names its inputs)."""
        if key not in self._sessions:
            path = graph_path(self.graph_dir, key, precision_of(self.provider))
            cache = self.graph_dir / "trt_cache"
            self._sessions[key] = ort_session(
                path, self.provider, threads=self.threads, trt_cache=cache
            )
        feeds = {n: np.ascontiguousarray(a) for n, a in zip(GRAPH_IO[key][0], args, strict=True)}
        return np.asarray(self._sessions[key].run(None, feeds)[0], dtype=np.float32)

    def loop(self, cond: Array, noise: Array, k: int) -> NDArray[np.float32]:
        """The DDIM loop on the host around the denoising graph."""
        if k not in self._schedulers:
            self._schedulers[k] = ddim_scheduler(self.dp_cfg, k)

        def eps_fn(x: torch.Tensor, kk: torch.Tensor) -> torch.Tensor:
            return torch.from_numpy(self.call("step", x.numpy(), kk.numpy(), cond))

        out = ddim_sample(eps_fn, torch.from_numpy(noise), self._schedulers[k])
        return np.asarray(out.numpy(), dtype=np.float32)

    def dp_e2e(self, images: Array, proprio: Array, noise: Array) -> NDArray[np.float32]:
        """Images and proprioception to an action chunk (K = 10)."""
        return self.call("unrolled", self.call("encoder", images, proprio), noise)


class TorchBackend:
    """Torch eager over the EMA networks (fp32), on the CPU or CUDA."""

    def __init__(self, provider: str, nets: Mapping[str, Net], *, threads: int = 1) -> None:
        self.provider = provider
        self.device = torch.device("cuda" if "cuda" in provider else "cpu")
        disable_tf32()
        if self.device.type == "cpu":
            torch.set_num_threads(int(threads))
        self.nets = {arm: net.to(self.device).eval() for arm, net in nets.items()}
        modules = graph_modules(self.nets, 10)
        self._modules = {key: m.to(self.device) for key, m in modules.items()}

    def _tensor(self, x: Array) -> torch.Tensor:
        return torch.from_numpy(np.array(x, order="C")).to(self.device)

    def call(self, key: str, *args: Array) -> NDArray[np.float32]:
        """Run the module behind one graph."""
        with torch.inference_mode():
            out: torch.Tensor = self._modules[key](*(self._tensor(a) for a in args))
        return out.cpu().numpy().astype(np.float32)

    def loop(self, cond: Array, noise: Array, k: int) -> NDArray[np.float32]:
        """The DDIM loop on the device."""
        net = self.nets["dp"]
        assert isinstance(net, DiffusionPolicyNet)
        with torch.inference_mode():
            c = self._tensor(cond)
            out = ddim_sample(
                lambda x, kk: net.predict_noise(x, kk, c), self._tensor(noise), net.ddim(k)
            )
        return out.cpu().numpy().astype(np.float32)

    def dp_e2e(self, images: Array, proprio: Array, noise: Array) -> NDArray[np.float32]:
        """Images and proprioception to an action chunk (K = 10)."""
        net = self.nets["dp"]
        assert isinstance(net, DiffusionPolicyNet)
        with torch.inference_mode():
            out = net.sample(
                self._tensor(images), self._tensor(proprio), torch.from_numpy(noise), 10
            )
        return out.cpu().numpy().astype(np.float32)


type Backend = OrtBackend | TorchBackend


def make_backend(
    provider: str, nets: Mapping[str, Net], graph_dir: Path, *, threads: int = 1
) -> Backend:
    """Build the backend of one provider."""
    if provider.startswith("torch_"):
        return TorchBackend(provider, nets, threads=threads)
    disable_tf32()
    dp = nets.get("dp")
    dp_cfg = dp.cfg if isinstance(dp, DiffusionPolicyNet) else DPConfig()
    return OrtBackend(provider, graph_dir, dp_cfg, threads=threads)
