"""Bounded raw-image decoding; deterministic occurrence-keyed source augmentation."""

import hashlib
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .sampling import EpochSampler

cv2.setNumThreads(1)


class Occurrences(EpochSampler):
    def __iter__(self):
        if self.order is None:
            self.start_epoch(self.epoch)
        return iter(
            (int(self.order[k]), self.epoch, k) for k in range(self.cursor, len(self.order))
        )


def crop(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) > 7
    ys = np.flatnonzero(gray.any(1))
    xs = np.flatnonzero(gray.any(0))
    return image[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] if len(xs) and len(ys) else image


class Images(Dataset):
    def __init__(self, frame, size, pre="rgb", training=False, seed=42):
        self.frame = frame.reset_index(drop=True)
        self.size = size
        self.pre = pre
        self.training = training
        self.seed = seed

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, item):
        epoch = position = 0
        if isinstance(item, tuple):
            item, epoch, position = item
        row = self.frame.iloc[item]
        image = cv2.imread(str(row.path))
        if image is None:
            raise ValueError(f"Cannot decode {row.path}")
        image = crop(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if self.pre == "clahe":
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
        key = int.from_bytes(
            hashlib.sha256(f"{self.seed}/{epoch}/{position}".encode()).digest()[:8], "little"
        )
        if self.training:
            r = np.random.default_rng(key)
            n = self.size
            matrix = cv2.getRotationMatrix2D(
                (n / 2, n / 2), float(r.uniform(-180, 180)), float(r.uniform(0.9, 1.1))
            )
            matrix[:, 2] += r.uniform(-0.03, 0.03, 2) * n
            image = cv2.warpAffine(image, matrix, (n, n), flags=cv2.INTER_LINEAR)
            if r.random() < 0.5:
                image = image[:, ::-1]
            if r.random() < 0.5:
                image = image[::-1]
            x = image.astype(np.float32) / 255
            lum = x.mean(2, keepdims=True)
            x = lum + r.uniform(0.85, 1.15) * (x - lum)
            mu = x.mean((0, 1), keepdims=True)
            x = mu + r.uniform(0.8, 1.2) * (x - mu)
            x = np.clip(x * r.uniform(0.8, 1.2), 0, 1)
            if r.random() < 0.25:
                x = x ** r.uniform(0.8, 1.2)
            image = (x * 255).astype(np.uint8)
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            hsv[:, :, 0] = (
                (hsv[:, :, 0].astype(int) + int(r.uniform(-0.02, 0.02) * 180)) % 180
            ).astype(np.uint8)
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            if r.random() < 0.1:
                image = cv2.GaussianBlur(image, (0, 0), float(r.uniform(0.1, 1.0)))
            if r.random() < 0.15:
                small = max(1, int(n * r.uniform(0.75, 1.0)))
                image = cv2.resize(cv2.resize(image, (small, small)), (n, n))
            if r.random() < 0.15:
                ok, b = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(70, 101))],
                )
                if not ok:
                    raise ValueError("JPEG augmentation failed")
                image = cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        return x, int(row.get("grade", -1)), int(item)


def loader(data, sampler=None, workers=4, batch=1):
    return DataLoader(
        data,
        batch_size=batch,
        sampler=sampler,
        num_workers=workers,
        prefetch_factor=1 if workers else None,
        persistent_workers=bool(workers),
        multiprocessing_context="spawn" if workers else None,
        pin_memory=False,
        generator=torch.Generator().manual_seed(9127),
    )


def views(x, policy):
    if policy == "single":
        return [x]
    return [
        torch.rot90(x, k, (-2, -1)).flip(-1) if reflect else torch.rot90(x, k, (-2, -1))
        for reflect in (False, True)
        for k in range(4)
    ]
