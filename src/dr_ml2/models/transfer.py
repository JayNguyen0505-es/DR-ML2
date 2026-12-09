from collections import defaultdict

import torch


def packed_to_cuda(model, memory_format=torch.channels_last):
    """Move model state in a few contiguous allocations and restore tensor views."""
    model.to(memory_format=memory_format)
    groups = defaultdict(list)
    for module in model.modules():
        for name, tensor in module.named_parameters(recurse=False):
            groups[tensor.dtype].append((module, name, tensor.detach(), tensor.requires_grad))
        for name, tensor in module.named_buffers(recurse=False):
            groups[tensor.dtype].append((module, name, tensor.detach(), None))
    for entries in groups.values():
        storage_order = [torch.as_strided(t, (t.numel(),), (1,)) for _, _, t, _ in entries]
        flat = torch.cat(storage_order).to("cuda")
        offset = 0
        for module, name, original, requires_grad in entries:
            size = original.numel()
            view = flat.narrow(0, offset, size).as_strided(original.shape, original.stride())
            if requires_grad is None:
                setattr(module, name, view)
            else:
                setattr(module, name, torch.nn.Parameter(view, requires_grad=requires_grad))
            offset += size
    return model
