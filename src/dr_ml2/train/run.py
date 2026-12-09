"""Configuration adapters around the retained research training loops."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dr_ml2.models.checkpointing import CheckpointedBlocks
from dr_ml2.runtime import configure_device, save, seed_all, sha


def sources_only(frame):
    if not set(frame.source) <= {"APTOS", "EyePACS", "FGADR"}:
        raise ValueError("Only APTOS, EyePACS and FGADR may enter fitting")
    if frame.duplicated(["source", "id"]).any() or not frame.grade.between(0, 4).all():
        raise ValueError("Invalid source manifest")


def run_multisource(config, progressive=False):
    from . import multisource, progressive as progressive_module

    module = progressive_module if progressive else multisource
    seed_all(config["seed"])
    module.DEVICE = configure_device(config)
    module.BATCH = config["batch"]
    module.ACCUM = config["accumulation"]
    module.RESOLUTION = config["resolution"]
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(config["manifest"], dtype={"id": str})
    if "selected" in frame:
        frame = frame.loc[frame.selected.astype(bool)]
    sources_only(frame)
    train = frame.loc[frame.split.eq("train")]
    val = {s: frame.loc[frame.source.eq(s) & frame.split.eq("val")] for s in module.SOURCES}
    if not len(train) or any(not len(f) for f in val.values()):
        raise ValueError("Empty source split")
    identity = {
        **config,
        "manifest_sha256": sha(config["manifest"]),
        "initializer_sha256": sha(config["initial_checkpoint"]),
    }
    if (output / "config.json").exists():
        from dr_ml2.runtime import read

        if read(output / "config.json") != identity:
            raise ValueError("Changed training inputs")
    else:
        save(output / "config.json", identity)
    model = module.load_model(config["initial_checkpoint"], device=module.DEVICE)
    if config.get("checkpoint_activations"):
        model.encoder.blocks = CheckpointedBlocks(*model.encoder.blocks.children())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["initial_lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"] * config["batches"] // module.ACCUM,
        eta_min=config["final_lr"],
    )
    rng = np.random.default_rng(config["seed"])
    history = []
    latest = output / "latest.pth"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
            group["lr"] = lr
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if module.DEVICE == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
    module.fit(
        model,
        optimizer,
        scheduler,
        rng,
        train,
        val,
        config["epochs"],
        config["batches"],
        history,
        SimpleNamespace(output=output, workers=config["workers"]),
    )
    (output / "DONE").touch()


def run_stage(stage, config):
    if stage in ("stage1", "stage2"):
        importlib.import_module("dr_ml2.train.paper_" + stage).run(config)
    elif stage in ("a", "i"):
        run_multisource(config, progressive=stage == "i")
    elif stage == "b7":
        if config["fit"]["model"] != "b7":
            raise ValueError("Only the completed B7 training line is packaged")
        from .fullb import run

        train = pd.read_csv(config["train_manifest"])
        select = pd.read_csv(config["select_manifest"])
        sources_only(train)
        sources_only(select)
        if set(zip(train.source, train.id)) & set(zip(select.source, select.id)):
            raise ValueError("Train/select overlap")
        run(config)
    else:
        raise ValueError(stage)
