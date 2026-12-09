"""FULLB precision-preserving hooks, with unchanged parameter names."""

import torch
from torch.utils.checkpoint import checkpoint


def fp32_input(module, args):
    return tuple(
        x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in args
    )


def fp32_scale(self, x):
    with torch.autocast(x.device.type, enabled=False):
        return x.float() * self.gamma.float()


class FP32Head(torch.nn.Linear):
    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return torch.nn.functional.linear(x.float(), self.weight, self.bias)


def head32(module):
    # Preserve state-dict names by changing the leaf class without adding a wrapper prefix.
    for child in module.modules():
        if type(child) is torch.nn.Linear:
            child.__class__ = FP32Head


def checkpoint_forward(original, x, *args, **kwargs):
    if torch.is_grad_enabled():
        return checkpoint(original, x, *args, use_reentrant=False, **kwargs)
    return original(x, *args, **kwargs)
