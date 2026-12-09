"""Frozen B7 and ITUNE DINOv2-member factories; no automatic downloads."""

import functools
import types
import torch
import timm
from .paper import CBAM
from .precision import fp32_input, fp32_scale, head32, checkpoint_forward
from dr_ml2.recipes import MODELS


class B7(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.cbam = CBAM(encoder.num_features)
        self.head = torch.nn.Linear(encoder.num_features, 1)

    def forward(self, x):
        x = self.cbam(self.encoder.forward_features(x))
        return self.head(x.float().mean((2, 3)))


def create(name, size, initialize=False, checkpointing=True):
    c = MODELS[name]
    if name not in MODELS:
        raise ValueError(name)
    kw = dict(num_classes=0 if name == "b7" else 1, pretrained=initialize, drop_path_rate=0.0)
    if name == "dinov2":
        kw["img_size"] = size
    net = timm.create_model(c["timm"], **kw)
    if name == "b7":
        net = B7(net)
    sensitive = ("Block", "InvertedResidual", "DepthwiseSeparableConv", "EdgeResidual")
    for m in net.modules():
        if type(m).__name__ in sensitive:
            m.register_forward_pre_hook(fp32_input)
        if type(m).__name__ == "LayerScale":
            m.forward = types.MethodType(fp32_scale, m)
    for h in ("head", "classifier"):
        if hasattr(net, h):
            getattr(net, h).register_forward_pre_hook(fp32_input)
            head32(getattr(net, h))
    if checkpointing:
        if hasattr(net, "set_grad_checkpointing"):
            net.set_grad_checkpointing(True)
        elif hasattr(net, "encoder") and hasattr(net.encoder, "set_grad_checkpointing"):
            net.encoder.set_grad_checkpointing(True)
        elif hasattr(net, "blocks"):
            for b in net.blocks:
                b.forward = functools.partial(checkpoint_forward, b.forward)
    return net


def score(output, name):
    output = output.float()
    return (
        (output.softmax(-1) * torch.arange(5, device=output.device)).sum(-1)
        if MODELS[name]["head"] == "ce"
        else output.flatten()
    )


def groups(net, name, stage):
    c = MODELS[name]
    result = []
    for key, p in net.named_parameters():
        if not p.requires_grad:
            continue
        head = key.startswith("head.") or key.startswith("classifier.")
        lr = c["head_lr"][stage] if head else c["lr"][stage]
        result.append(
            dict(
                params=[p],
                lr=lr,
                weight_decay=0.0 if p.ndim <= 1 or key.endswith(".bias") else c["wd"],
            )
        )
    compact = {}
    for g in result:
        key = (g["lr"], g["weight_decay"])
        if key not in compact:
            compact[key] = dict(params=[], lr=g["lr"], weight_decay=g["weight_decay"])
        compact[key]["params"] += g["params"]
    return list(compact.values())
