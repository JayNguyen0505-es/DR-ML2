from contextlib import contextmanager, nullcontext

from torch import nn
from torch.utils.checkpoint import checkpoint


@contextmanager
def temporary_bn_state(block):
    """Keep recomputation from applying a second update to running statistics."""
    saved = []
    for module in block.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
            buffers = (module.running_mean, module.running_var, module.num_batches_tracked)
            saved.append((module, buffers))
            module.running_mean, module.running_var, module.num_batches_tracked = (
                v.clone() for v in buffers
            )
    try:
        yield
    finally:
        for module, buffers in saved:
            module.running_mean, module.running_var, module.num_batches_tracked = buffers


class CheckpointedBlocks(nn.Sequential):
    def forward(self, x):
        if not self.training:
            return super().forward(x)
        for block in self:

            def contexts(current=block):
                return nullcontext(), temporary_bn_state(current)

            x = checkpoint(block, x, use_reentrant=False, context_fn=contexts)
        return x
