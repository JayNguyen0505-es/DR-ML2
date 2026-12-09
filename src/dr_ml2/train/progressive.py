from dr_ml2.models.paper import APTOSModel
import os
import time

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader, Dataset

from dr_ml2.data.augmentation import get_train_transforms, get_valid_transforms
from dr_ml2.runtime import amp

SOURCES = ("APTOS", "EyePACS", "FGADR")
DEVICE = "cpu"
RESOLUTION = 600
SEED = 42
BATCH = int(os.environ.get("I_BATCH", "8"))
assert BATCH in (2, 4, 8)
ACCUM = 16 // BATCH
RESOLUTION = 768
ALLOCATOR_BYTES = 13_000_000_000


def load_model(path, device="cuda", memory_format=torch.channels_last):
    model = APTOSModel("tf_efficientnet_b7_ns", num_classes=1, pretrained=False, use_cbam=True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if device == "cuda" and os.getenv("A_PACKED_TRANSFER") == "1":
        from dr_ml2.models.transfer import packed_to_cuda

        return packed_to_cuda(model, memory_format)
    return model.to(device=device, memory_format=memory_format)


class Retina(Dataset):
    def __init__(self, frame, training=False):
        self.paths = frame.cache.tolist()
        self.labels = frame.grade.tolist()
        self.transform = get_valid_transforms(RESOLUTION)
        if training:
            paper = get_train_transforms(RESOLUTION).transforms
            self.transform = A.Compose(
                [
                    *paper[:3],
                    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.12, p=0.6),
                    A.RandomGamma(gamma_limit=(70, 140), p=0.35),
                    A.GaussianBlur(blur_limit=(3, 7), p=0.2),
                    A.Downscale(
                        scale_range=(0.5, 1),
                        interpolation_pair={
                            "downscale": cv2.INTER_AREA,
                            "upscale": cv2.INTER_LINEAR,
                        },
                        p=0.3,
                    ),
                    A.ImageCompression(quality_range=(40, 95), p=0.25),
                    *paper[-2:],
                ]
            )
        self.training = training
        self.worker_seed = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.training and self.worker_seed is None:
            self.worker_seed = torch.initial_seed() % (2**32)
            self.transform.set_random_seed(self.worker_seed)
        image = cv2.imread(self.paths[idx])
        if image is None:
            raise ValueError(self.paths[idx])
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transform(image=rgb)["image"], self.labels[idx]


def loader(frame, training=False, workers=4):
    return DataLoader(
        Retina(frame, training),
        batch_size=BATCH,
        num_workers=workers,
        pin_memory=False,
        drop_last=training,
        prefetch_factor=1 if workers else None,
    )


def input_cuda(x):
    return x.to(device=DEVICE, memory_format=torch.channels_last, non_blocking=True)


def predict(model, x):
    with amp(DEVICE, "bf16"):
        return model(x).flatten().float()


def qwk(labels, grades):
    return cohen_kappa_score(labels, grades, labels=range(5), weights="quadratic")


def fit_thresholds(labels, scores):
    initial = np.arange(4) + 0.5
    simplex = np.vstack([initial, initial + 0.16 * np.eye(4)])
    result = minimize(
        lambda t: -qwk(labels, np.digitize(scores, np.sort(t))),
        initial,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 500},
    )
    return np.sort(result.x)


def draw(frame, batches, rng):
    pieces = []
    for index, source in enumerate(SOURCES):
        rows = frame.loc[frame.source == source]
        weights = 1 / np.sqrt(rows.grade.map(rows.grade.value_counts()).to_numpy())
        pieces.append(
            rows.iloc[
                rng.choice(
                    len(rows),
                    (batches * BATCH + 2 - index) // 3,
                    replace=True,
                    p=weights / weights.sum(),
                )
            ]
        )
    return pd.concat(pieces).sample(frac=1, random_state=rng)


@torch.inference_mode()
def validate(model, frames, workers):
    model.eval()
    scores = {}
    for source, frame in frames.items():
        scores[source] = np.concatenate(
            [predict(model, input_cuda(x)).cpu().numpy() for x, _ in loader(frame, workers=workers)]
        )
    threshold = fit_thresholds(
        np.concatenate([f.grade for f in frames.values()]), np.concatenate(list(scores.values()))
    )
    metrics = {
        f"qwk_{s}": qwk(f.grade, np.digitize(scores[s], threshold)) for s, f in frames.items()
    }
    metrics["mean_qwk"] = float(np.mean(list(metrics.values())))
    return threshold, metrics


def train_batches(model, optimizer, frame, batches, rng, workers, on_step=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start = time.monotonic()
    losses = []
    for step, (x, y) in enumerate(
        loader(draw(frame, batches, rng), training=True, workers=workers), 1
    ):
        loss = torch.nn.functional.smooth_l1_loss(
            predict(model, input_cuda(x)), y.to(DEVICE).float()
        )
        (loss / ACCUM).backward()
        if step % ACCUM == 0 or step == batches:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(loss.detach())
        if on_step is not None:
            on_step()
        if step % 20 == 0 or step == batches or (batches == 20 and step % 5 == 0):
            mean_loss = torch.stack(losses).mean().item()
            if not np.isfinite(mean_loss):
                raise FloatingPointError(mean_loss)
            print(
                f"batch {step}/{batches} loss={mean_loss:.4f} elapsed={time.monotonic()-start:.1f}s "
                f"peak_reserved_GiB={(torch.cuda.max_memory_reserved() if DEVICE == "cuda" else 0)/2**30:.2f}",
                flush=True,
            )
    return torch.stack(losses).mean().item(), time.monotonic() - start


def fit(model, optimizer, scheduler, rng, train, val, epochs, batches, history, args):
    best = max((r["mean_qwk"] for r in history), default=-np.inf)
    steps = len(history) * batches

    def advance():
        nonlocal steps
        steps += 1
        if steps % ACCUM == 0:
            scheduler.step()

    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
        loss, _ = train_batches(model, optimizer, train, batches, rng, args.workers, advance)
        thresholds, metrics = validate(model, val, args.workers)
        metrics.update(epoch=epoch, loss=loss, seconds=time.monotonic() - start)
        history.append(metrics)
        pd.DataFrame(history).to_csv(args.output / "epochs.csv", index=False)
        if metrics["mean_qwk"] > best:
            best = metrics["mean_qwk"]
            tmp = args.output / "best.tmp"
            torch.save(model.state_dict(), tmp)
            tmp.replace(args.output / "best.pth")
            np.save(args.output / "thresholds.npy", thresholds)
        if True:  # retain the final resumable state as well
            latest = args.output / "latest.tmp"
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if DEVICE == "cuda" else None,
                    history=history,
                ),
                latest,
            )
            latest.replace(args.output / "latest.pth")
        peak = (torch.cuda.max_memory_reserved() if DEVICE == "cuda" else 0) / 1e9
        print(
            f"epoch {epoch} {metrics} thresholds={thresholds.tolist()} peak_reserved_GB={peak:.2f}",
            flush=True,
        )
