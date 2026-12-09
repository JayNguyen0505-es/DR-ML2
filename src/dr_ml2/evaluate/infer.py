"""Resumable FP32 scoring, preserving historical and compact IO paths."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dr_ml2.data.compact import Images, loader, views
from dr_ml2.data.augmentation import get_valid_transforms
from dr_ml2.models.paper import APTOSModel
from dr_ml2.models.compact import create
from dr_ml2.models.transfer import packed_to_cuda
from dr_ml2.preprocessing import apply_clahe
from dr_ml2.runtime import configure_device, csv, read, save, sha


class Historical(torch.utils.data.Dataset):
    def __init__(self, frame, size):
        self.frame = frame
        self.transform = get_valid_transforms(size)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        import cv2

        image = cv2.imread(str(self.frame.iloc[i].path))
        if image is None:
            raise FileNotFoundError(self.frame.iloc[i].path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) > 7
        ys = np.flatnonzero(mask.any(1))
        xs = np.flatnonzero(mask.any(0))
        if len(ys) and len(xs):
            image = image[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        return self.transform(image=apply_clahe(image))["image"]


def run(config):
    device = configure_device(config)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(config["checkpoint"])
    manifest = Path(config["manifest"])
    if config.get("checkpoint_sha256") and sha(checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Changed checkpoint")
    identity = {
        **config,
        "checkpoint_sha256": sha(checkpoint),
        "manifest_sha256": sha(manifest),
        "precision": "FP32",
        "autocast": False,
        "tf32": False,
        "batch": 1,
    }
    if (output / "config.json").exists() and read(output / "config.json") != identity:
        raise ValueError("Changed inference identity")
    save(output / "config.json", identity)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    historical = config.get("historical", False)
    if historical:
        net = APTOSModel("tf_efficientnet_b7_ns", 1, pretrained=False, use_cbam=True)
    else:
        net = create(config["model"], config["size"], checkpointing=False)
    net.load_state_dict(state.get("state", state), strict=True)
    del state
    if device == "cuda":
        net = packed_to_cuda(
            net, memory_format=torch.contiguous_format if historical else torch.channels_last
        )
    else:
        net = net.to(device)
    net.eval()
    frame = pd.read_csv(manifest, dtype={"id": str, "exam": str})
    parts = []
    if not frame.id.is_unique:
        raise ValueError("Duplicate IDs")
    with torch.inference_mode():
        for start in range(0, len(frame), 32):
            part = output / f"part_{start:07d}.npy"
            n = min(32, len(frame) - start)
            if not part.exists():
                f = frame.iloc[start : start + n]
                values = []
                dl = (
                    torch.utils.data.DataLoader(
                        Historical(f, config["size"]), batch_size=1, num_workers=0
                    )
                    if historical
                    else loader(
                        Images(f, config["size"], config["pre"]),
                        workers=config.get("workers", 2),
                        batch=1,
                    )
                )
                for batch in dl:
                    x = (batch if historical else batch[0]).to(device)
                    if not historical:
                        x = x.contiguous(memory_format=torch.channels_last)
                    policy = config["policy"]
                    vv = [x, x.flip(-1), x.flip(-2)] if policy == "flips" else views(x, policy)
                    value = torch.stack([net(v).float().flatten() for v in vv]).mean(0)
                    if value.numel() != 1 or not torch.isfinite(value).all():
                        raise ValueError("Invalid network output")
                    values.append(value.item())
                with part.with_suffix(".tmp").open("wb") as file:
                    np.save(file, np.asarray(values, dtype=np.float64))
                part.with_suffix(".tmp").replace(part)
            values = np.load(part)
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError("Invalid committed chunk")
            parts.append(values)
    frame["score"] = np.concatenate(parts)
    if "cutoffs" in config:
        frame["pred"] = np.searchsorted(config["cutoffs"], frame.score, side="right")
    csv(output / "scores.csv", frame)
    (output / "DONE").touch()
