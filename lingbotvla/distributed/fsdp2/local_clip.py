"""L2 clip for a full world of FP32 row-sharded FSDP gradients."""
from collections import defaultdict
import logging
import os

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard


def storage_ranges(grads):
    """Merge adjacent active gradient slices in FSDP2's reduce-scatter buffers."""
    if any(g.layout != torch.strided or not g.is_contiguous() or g.is_neg() or g.is_conj()
           for g in grads):
        return grads
    buffers = defaultdict(list)
    for g in grads:
        if g.numel():
            key = (g.device, g.dtype, g.untyped_storage().data_ptr())
            buffers[key].append((g.storage_offset(), g))
    ranges = []
    for pieces in buffers.values():
        pieces.sort(key=lambda pair: pair[0])
        start, first = pieces[0]
        end = start + first.numel()
        for offset, grad in pieces[1:]:
            if offset < end:
                return grads
            if offset > end:
                ranges.append(first.as_strided((end - start,), (1,), start))
                start, first = offset, grad
            end = offset + grad.numel()
        ranges.append(first.as_strided((end - start,), (1,), start))
    return ranges or grads


@torch.no_grad()
def clip_shards(model, max_norm):
    parameters = list(model.parameters())
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, foreach=True)
    first = grads[0]
    if not isinstance(first, DTensor) or first.device_mesh.ndim != 1:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, foreach=True)
    mesh = first.device_mesh
    if not all(isinstance(g, DTensor) and g.device_mesh == mesh and
               len(g.placements) == 1 and isinstance(g.placements[0], Shard) and
               g.dtype == torch.float32 for g in grads):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, foreach=True)
    local = [g.to_local() for g in grads]
    ranges = storage_ranges(local) if os.environ.get("LINGBOT_CLIP_STORAGE_RANGES") == "1" else local
    norms = torch._foreach_norm(ranges, 2)
    squared = torch.stack(norms).square().sum()
    if ranges is not local and not getattr(model, "_checked_clip_ranges", False):
        reference = torch.stack(torch._foreach_norm(local, 2)).square().sum()
        if not torch.allclose(squared, reference, rtol=5e-5, atol=1e-12):
            raise RuntimeError("FSDP gradient range norm differs from the parameterwise reference")
        if dist.get_rank() == 0:
            logging.getLogger(__name__).info("FSDP clip ranges verified: %d local gradients in %d ranges", len(local), len(ranges))
        model._checked_clip_ranges = True
    dist.all_reduce(squared, group=mesh.get_group())
    norm = squared.sqrt()
    coefficient = (float(max_norm) / (norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(ranges, coefficient)
    return norm
