import numpy as np
import pandas as pd
import torch
from dr_ml2.data.sampling import EpochSampler
from dr_ml2.models.checkpointing import CheckpointedBlocks
from dr_ml2.train.multisource import draw
from dr_ml2.train import multisource


def test_sampler_resume_commits_only_consumed_rows():
    sampler = EpochSampler([1.0, 2.0, 3.0, 4.0], seed=42, multiplier=2)
    sampler.start_epoch(0)
    order = list(sampler)
    sampler.commit(3)
    restored = EpochSampler([1.0, 2.0, 3.0, 4.0], state=sampler.state_dict())
    assert list(restored) == order[3:]
    assert set(order) >= set(range(4))


def test_source_sampler_equal_source_and_inverse_sqrt_frequency():
    f = pd.DataFrame(
        {"source": ["APTOS"] * 5 + ["EyePACS"] * 5 + ["FGADR"] * 5, "grade": list(range(5)) * 3}
    )
    old = multisource.BATCH
    try:
        multisource.BATCH = 8
        sampled = draw(f, 6, np.random.default_rng(42))
        assert sampled.groupby("source").size().to_dict() == {
            "APTOS": 16,
            "EyePACS": 16,
            "FGADR": 16,
        }
    finally:
        multisource.BATCH = old


def test_checkpointing_bn_recomputation_updates_once():
    block = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4), torch.nn.ReLU())
    net = CheckpointedBlocks(block).train()
    x = torch.randn(2, 3, 4, 4, requires_grad=True)
    net(x).sum().backward()
    assert block[1].num_batches_tracked.item() == 1
