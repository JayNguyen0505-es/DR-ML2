"""Epoch-boundary restart metadata for the historical Paper training loops."""

import random
from pathlib import Path
import numpy as np
import torch
from dr_ml2.runtime import read, save, sha


def initialize(output, config):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    identity = {**config, "labels_sha256": sha(config["labels"])}
    if config.get("pretrain_path"):
        identity["initializer_sha256"] = sha(config["pretrain_path"])
    if (out / "config.json").exists() and read(out / "config.json") != identity:
        raise ValueError("Changed Paper training inputs")
    save(out / "config.json", identity)
    return out


def restore(out, model, optimizer, scheduler=None, scaler=None):
    path = out / "latest.pth"
    if not path.exists():
        return 0, -1.0
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    return state["epoch"], state["best_qwk"]


def commit(out, epoch, best, model, optimizer, scheduler=None, scaler=None):
    state = dict(
        epoch=epoch,
        best_qwk=best,
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        scaler=scaler.state_dict() if scaler is not None else None,
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    )
    temp = out / "latest.tmp.pth"
    torch.save(state, temp)
    temp.replace(out / "latest.pth")
