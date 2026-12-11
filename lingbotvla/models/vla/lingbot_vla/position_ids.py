"""Position IDs for the structured image-prefix path used by VLA training."""
import torch


def structured_prefix_position_ids(pad_masks, img_masks, grid_thw, num_patch, merge_size, use_boundaries):
    """Match Qwen3VL image/text positions without host reads or per-image loops.

    Images precede all other prefix tokens. Each image has the same number of
    output patches, while its temporal and spatial grid may differ. Entire
    image segments are either present or padded according to img_masks.
    """
    batch, nimages = img_masks.shape
    if not use_boundaries:
        pos = pad_masks.long().cumsum(-1) - 1
        return pos.masked_fill(~pad_masks.bool(), 1).unsqueeze(0).expand(3, -1, -1)

    grid = grid_thw.reshape(batch, nimages, 3).long()
    t, h, w = grid.unbind(-1)
    h = torch.div(h, merge_size, rounding_mode='floor')
    w = torch.div(w, merge_size, rounding_mode='floor')
    active = img_masks.bool()
    advances = (torch.maximum(torch.maximum(t, h), w) + 2) * active.long()
    bases = advances.cumsum(dim=1) - advances
    patch = torch.arange(num_patch, device=grid.device).view(1, 1, -1)
    hw = h * w
    # Padding grids may be zero; they are masked below.
    safe_hw = hw.clamp_min(1).unsqueeze(-1)
    safe_w = w.clamp_min(1).unsqueeze(-1)
    patch_pos = torch.stack((
        torch.div(patch, safe_hw, rounding_mode='floor').expand(batch, nimages, -1),
        torch.div(patch, safe_w, rounding_mode='floor').remainder(h.clamp_min(1).unsqueeze(-1)),
        patch.remainder(safe_w),
    ), dim=0) + bases.unsqueeze(0).unsqueeze(-1) + 1
    start = bases.unsqueeze(0).unsqueeze(-1).expand(3, -1, -1, 1)
    end = (bases + advances - 1).unsqueeze(0).unsqueeze(-1).expand(3, -1, -1, 1)
    image_pos = torch.cat((start, patch_pos, end), dim=-1).flatten(2)
    image_len = nimages * (num_patch + 2)
    rest_mask = pad_masks[:, image_len:].bool()
    rest_pos = advances.sum(dim=1, keepdim=True) + rest_mask.long().cumsum(-1) - 1
    result = torch.cat((image_pos, rest_pos.unsqueeze(0).expand(3, -1, -1)), dim=-1)
    return result.masked_fill(~pad_masks.bool().unsqueeze(0), 1)
