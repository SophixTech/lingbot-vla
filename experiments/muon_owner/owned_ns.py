"""Experimental whole-matrix work assignment. No change to NS arithmetic."""
import torch
import torch.distributed as dist

def owned_newton_schulz(full, ns_fn, coefficients, steps, eps, group=None):
    """Distribute matrices along batch dimension, then recover original ordering.

    All ranks receive the same full input from the existing storage AllGather.
    Padding affects communication only: padded matrices never enter NS.
    Requires identical inputs/configuration on all ranks, as in the existing path.
    """
    world=dist.get_world_size(group);rank=dist.get_rank(group)
    n=full.shape[0]
    if world==1 or n<2:
        return ns_fn(full,coefficients,steps,eps)
    width=(n+world-1)//world
    lo=min(rank*width,n);hi=min(lo+width,n)
    packed=torch.zeros((width,*full.shape[1:]),dtype=full.dtype,device=full.device)
    if hi>lo:
        packed[:hi-lo].copy_(ns_fn(full[lo:hi],coefficients,steps,eps))
    received=[torch.empty_like(packed) for _ in range(world)]
    dist.all_gather(received,packed,group=group)
    return torch.cat(received,dim=0)[:n]
