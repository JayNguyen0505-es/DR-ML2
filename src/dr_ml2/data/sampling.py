"""Committed occurrence sampler from FULLB; no image cache."""

import math
import numpy as np
import torch
from torch.utils.data import Sampler


class EpochSampler(Sampler):
    """Always cover every image, then balance source/class with weighted extra draws.

    The loader may prefetch arbitrarily far; only the training loop commits cursor.
    No hidden RNG in Dataset workers. Saved order is independent of worker count.
    """

    def __init__(self, weights, seed=42, multiplier=2.0, state=None):
        self.weights = torch.as_tensor(np.array(weights), dtype=torch.double)
        self.seed, self.multiplier, self.epoch, self.cursor = seed, multiplier, 0, 0
        if multiplier < 1:
            raise ValueError("Full-budget epochs require multiplier >= 1")
        self.order = None
        if state is not None:
            self.load_state_dict(state)

    def start_epoch(self, epoch):
        self.epoch, self.cursor = epoch, 0
        g = torch.Generator().manual_seed(self.seed + epoch)
        n = len(self.weights)
        base = torch.randperm(n, generator=g)
        extra = max(0, math.ceil(n * self.multiplier) - n)
        if extra:
            base = torch.cat([base, torch.multinomial(self.weights, extra, True, generator=g)])
        self.order = base[torch.randperm(len(base), generator=g)]

    def __iter__(self):
        if self.order is None:
            self.start_epoch(self.epoch)
        return iter(self.order[self.cursor :].tolist())

    def __len__(self):
        return (
            len(self.order)
            if self.order is not None
            else math.ceil(len(self.weights) * self.multiplier)
        ) - self.cursor

    def commit(self, n):
        self.cursor += n
        assert self.cursor <= len(self.order)

    def state_dict(self):
        return dict(
            seed=self.seed,
            multiplier=self.multiplier,
            epoch=self.epoch,
            cursor=self.cursor,
            order=self.order,
        )

    def load_state_dict(self, state):
        for key in ("seed", "multiplier", "epoch", "cursor", "order"):
            setattr(self, key, state[key])
