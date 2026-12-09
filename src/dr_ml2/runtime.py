"""Portable configuration, bounded resource setup, and atomic artifacts."""

import hashlib
import json
import os
import random
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


save_json = save


def read(path):
    return json.loads(Path(path).read_text())


def csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    frame.to_csv(tmp, index=False, float_format="%.17g")
    tmp.replace(path)


def status(message):
    print(f'[{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%F %H:%M} VN] {message}', flush=True)


def deadline():
    """A historical deadline is deliberately not applied to a reproduction."""


def group_keys(frame):
    patient = frame.patient.fillna(frame.id) if "patient" in frame else frame.id
    return (frame.source.astype(str) + "/" + patient.astype(str)).to_numpy()


def fold(groups, seed=42):
    return np.array(
        [int(hashlib.sha256(f"{seed}/{g}".encode()).hexdigest(), 16) % 3 for g in groups]
    )


def load_config(path):
    def expand(v):
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, str):
            result = os.path.expandvars(v)
            if "${" in result:
                raise ValueError(f"Set the environment variable in {v}")
            return result
        return v

    config = expand(yaml.safe_load(Path(path).read_text()))
    cache = Path(config.get("runtime_cache", "artifacts/runtime_cache")).resolve()
    for key, sub in {
        "TMPDIR": "tmp",
        "HF_HOME": "hf",
        "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "xdg",
        "MPLCONFIGDIR": "matplotlib",
        "CUDA_CACHE_PATH": "cuda",
    }.items():
        target = cache / sub
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if not 0 <= config.get("workers", 0) <= 6:
        raise ValueError("workers must be 0..6")
    return config


def seed_all(seed=42):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def amp(device, precision="bf16"):
    import torch

    return (
        torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
        if device == "cuda"
        else nullcontext()
    )


def configure_device(config):
    import torch

    device = config.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda":
        if os.environ.get("DR_ML2_GPU_WRAPPED") != "1":
            raise RuntimeError(
                "Launch through scripts/gpu_stage.sh and the central GPU_RUN_SH wrapper"
            )
        project = Path(os.environ["DR_PROJECT_ROOT"]).resolve()
        available = (
            int(
                next(
                    x.split()[1]
                    for x in Path("/proc/meminfo").read_text().splitlines()
                    if x.startswith("MemAvailable:")
                )
            )
            * 1024
        )
        processes = []
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit() or int(proc.name) == os.getpid():
                continue
            try:
                if (proc / "cwd").resolve().is_relative_to(project) and any(
                    str(fd.readlink()).startswith("/dev/nvidia") for fd in (proc / "fd").iterdir()
                ):
                    processes.append(proc.name)
            except (OSError, PermissionError):
                continue
        if available < 24 * 1024**3 or len(processes) >= 2:
            raise RuntimeError("24 GiB / two-process memory gate closed; resume later")
        budget = config.get("gpu_budget_bytes", 10_000_000_000)
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, budget / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return device
