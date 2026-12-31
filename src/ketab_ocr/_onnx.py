"""One place to open ONNX models: CPU or GPU, optional threads, no spinning (KETAB_SPIN=1 spins), warnings off."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort

WEBGPU = "WebGpuExecutionProvider"
DEVICES = ("cpu", "gpu")


@lru_cache(maxsize=1)
def _plugin_device():
    """Register the WebGPU plugin once and return its first adapter (Metal on macOS)."""
    try:
        import onnxruntime_ep_webgpu as plugin
    except ImportError as error:
        raise RuntimeError("the gpu device needs: pip install 'ketab-ocr[gpu]'") from error
    ort.set_default_logger_severity(3)  # placement notes (small ops kept on CPU) go to the process logger
    ort.register_execution_provider_library("webgpu", plugin.get_library_path())
    for device in ort.get_ep_devices():
        if device.ep_name == plugin.get_ep_name():
            return device
    raise RuntimeError("the gpu device: no WebGPU adapter found")


def resolve_device(device: str | None = None) -> str:
    """``device`` if given, else the ``KETAB_DEVICE`` environment variable, else "cpu"; checked."""
    name = (device or os.environ.get("KETAB_DEVICE") or "cpu").lower()
    if name not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}, not {name!r}")
    return name


def spinning() -> bool:
    """Whether idle ONNX Runtime threads busy-wait for work: only with ``KETAB_SPIN=1``."""
    return os.environ.get("KETAB_SPIN", "0") == "1"


def session(model_path: str | Path, threads: int | None = None, device: str | None = None) -> ort.InferenceSession:
    """An inference session on ``device``: "cpu", or "gpu" (WebGPU: Metal on macOS, Direct3D 12 on Windows, Vulkan on
    Linux; needs ``pip install 'ketab-ocr[gpu]'``). On the GPU, the few small operations it has no kernel for run on
    the CPU. ``threads``: CPU threads (default: ONNX Runtime's choice)."""
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only (some exported graphs carry harmless unused initializers)
    if threads:
        options.intra_op_num_threads = threads
    # Idle worker threads sleep instead of busy-waiting: same speed or better, a third of the CPU time. KETAB_SPIN=1
    # brings back ONNX Runtime's default (spinning), which can shave latency on cores reserved for one request.
    spin = "1" if spinning() else "0"
    options.add_session_config_entry("session.intra_op.allow_spinning", spin)
    options.add_session_config_entry("session.inter_op.allow_spinning", spin)
    if resolve_device(device) == "cpu":
        return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    if WEBGPU in ort.get_available_providers():  # built into this onnxruntime
        return ort.InferenceSession(str(model_path), options, providers=[WEBGPU, "CPUExecutionProvider"])
    options.add_provider_for_devices([_plugin_device()], {})
    return ort.InferenceSession(str(model_path), options)
