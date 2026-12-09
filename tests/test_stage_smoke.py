"""Exercise copied train loops through tiny CPU-only model substitutes."""

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from dr_ml2.runtime import sha
from dr_ml2.train.run import run_multisource
from dr_ml2.train import multisource, progressive, fullb


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 2, 1)
        self.head = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.head(self.encoder(x).mean((2, 3)))


def dataset(tmp_path):
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), np.full((20, 20, 3), 100, dtype=np.uint8))
    rows = [
        dict(id=f"{source}_{grade}", source=source, grade=grade, path=str(path), cache=str(path))
        for source in ("APTOS", "EyePACS", "FGADR")
        for grade in (0, 2)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("is_progressive", [False, True])
def test_a_i_cpu_epoch_and_resume(tmp_path, monkeypatch, is_progressive):
    f = dataset(tmp_path)
    allrows = pd.concat(
        [f.assign(split="train"), f.assign(id=f.id + "_val", split="val")], ignore_index=True
    )
    path = tmp_path / "manifest.csv"
    allrows.to_csv(path, index=False)
    initializer = tmp_path / "initial.pth"
    torch.save(Tiny().state_dict(), initializer)
    module = progressive if is_progressive else multisource
    monkeypatch.setattr(module, "load_model", lambda *args, **kwargs: Tiny())
    config = dict(
        seed=42,
        device="cpu",
        workers=0,
        epochs=1,
        batches=6,
        resolution=16,
        batch=8,
        accumulation=2,
        initial_lr=1e-5,
        final_lr=1e-6,
        weight_decay=1e-5,
        manifest=str(path),
        initial_checkpoint=str(initializer),
        output=str(tmp_path / "run"),
    )
    run_multisource(config, progressive=is_progressive)
    assert (tmp_path / "run/latest.pth").exists() and (tmp_path / "run/DONE").exists()
    run_multisource(config, progressive=is_progressive)


def test_b7_copied_loop_cpu_with_tiny_model(tmp_path, monkeypatch):
    f = dataset(tmp_path)
    train = tmp_path / "train.csv"
    select = tmp_path / "select.csv"
    f.to_csv(train, index=False)
    f.assign(id=f.id + "_val").to_csv(select, index=False)
    initial = tmp_path / "initial.pth"
    torch.save(Tiny().state_dict(), initial)
    monkeypatch.setattr(fullb, "create", lambda *args, **kwargs: Tiny())
    original_loader = fullb.loader
    monkeypatch.setattr(
        fullb,
        "loader",
        lambda data, sampler=None, workers=0, batch=1: original_loader(
            data, sampler=sampler, workers=0, batch=batch
        ),
    )
    config = dict(
        device="cpu",
        workers=0,
        output=str(tmp_path / "run"),
        train_manifest=str(train),
        select_manifest=str(select),
        fit=dict(
            model="b7",
            size=16,
            epochs=1,
            batch=4,
            checkpointing=False,
            pre="clahe",
            lr=2e-5,
            head_lr=2e-4,
            initializer=str(initial),
            initializer_sha256=sha(initial),
        ),
    )
    fullb.run(config)
    assert (tmp_path / "run/best.pth").exists() and (tmp_path / "run/DONE").exists()
