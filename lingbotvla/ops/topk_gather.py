"""Gather a router's selected scores. Top-k indices are distinct in each row."""
import torch


class GatherTopKScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, indices):
        ctx.save_for_backward(indices)
        ctx.experts = scores.shape[1]
        return scores.gather(1, indices)

    @staticmethod
    def backward(ctx, gradient):
        (indices,) = ctx.saved_tensors
        experts = torch.arange(ctx.experts, device=indices.device)
        selected = indices.unsqueeze(1) == experts.view(1, -1, 1)
        # At most one slot contributes to any (token, expert) position.
        # This form lets Inductor fuse the selection with sigmoid_backward.
        return torch.where(selected, gradient.unsqueeze(1), 0).sum(-1), None
