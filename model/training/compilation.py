"""Configure bounded compilation for online and offline physics pretraining."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch


def compile_pretraining_model(
    model: torch.nn.Module, device: torch.device, enabled: bool, world_size: int = 1
) -> bool:
    """Compile a model in place without changing its parameters or training options.

    Args:
        model (torch.nn.Module): Unwrapped pretraining model, moved to device.
        device (torch.device): Training device; only CUDA is compiled here.
        enabled (bool): Whether ordinary physics pretraining can be compiled.
            The PRETRAIN_COMPILE=0 environment override disables this optimization.
        world_size (int): Positive distributed rank count; defaults to one. DDP
            uses kernel fusion without training CUDA capture to preserve
            communication hooks and ordinary gradient clearing.

    Returns:
        bool: Whether in-place compilation was installed. Parameter names,
        checkpoint layout, precision, and optimizer settings are unchanged. Compiler
        caches and temporary files are kept in the repository; compilation defaults
        to one CPU worker to limit host RAM. Actual compilation is lazy.

    Raises:
        OSError: Workspace cache directories cannot be created.
        ValueError: The compiler worker count or world size is not a positive integer.
        RuntimeError: PyTorch cannot initialize the requested compiler.
    """
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if (
        not enabled
        or device.type != "cuda"
        or os.environ.get("PRETRAIN_COMPILE", "1") == "0"
    ):
        return False
    root = Path(__file__).resolve().parents[2]
    fallback = root / ".cache/pretraining_compile"
    cache = Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", str(fallback))).resolve()
    if not cache.is_relative_to(root):
        cache = fallback
    # Multiprocessing places Unix sockets under TMPDIR. A nested compiler cache
    # can exceed AF_UNIX path limits and silently stall worker tensor transport.
    temporary = root / ".cache" / "pretrain_tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache)
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    os.environ["TMPDIR"] = str(temporary)
    tempfile.tempdir = str(temporary)
    workers = int(os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "1"))
    if workers < 1:
        raise ValueError("TORCHINDUCTOR_COMPILE_THREADS must be positive")
    import torch._inductor.config as compiler_config

    compiler_config.compile_threads = workers
    mode = "reduce-overhead" if world_size == 1 else "default"
    model.compile(mode=mode)
    print(
        f"Pretraining model: TorchInductor ({mode}); {workers} compiler worker(s)/rank. "
        "The first optimizer step includes compilation; training precision is unchanged.",
        flush=True,
    )
    return True
