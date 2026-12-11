"""Cache camera geometry separately from the trainable Qwen vision position table."""
import torch


def interpolation_plan(grid, side, merge, device, dtype, share):
    indices, coefficients, order = [], [], []
    geometries = {}
    starts = {}
    offset = 0
    for t, h, w in grid:
        key = (h, w)
        if key not in geometries:
            rows = torch.linspace(0, side - 1, h, device="cpu")
            cols = torch.linspace(0, side - 1, w, device="cpu")
            r0, c0 = rows.int(), cols.int()
            r1 = (r0 + 1).clamp_max(side - 1)
            c1 = (c0 + 1).clamp_max(side - 1)
            dr, dc = rows - r0, cols - c0
            ids = torch.stack([(r[:, None] * side + c[None, :]).flatten()
                               for r, c in ((r0,c0), (r0,c1), (r1,c0), (r1,c1))])
            factors = torch.stack([(a[:, None] * b[None, :]).flatten()
                                   for a,b in ((1-dr,1-dc),(1-dr,dc),(dr,1-dc),(dr,dc))])
            perm = torch.arange(h*w, device="cpu").reshape(h//merge, merge, w//merge, merge).permute(0,2,1,3).reshape(-1)
            geometries[key] = (ids, factors, perm)
        ids, factors, perm = geometries[key]
        if not share or key not in starts:
            starts[key] = offset
            indices.append(ids)
            coefficients.append(factors)
            offset += h*w
        order.append((perm + starts[key]).repeat(t))
    return (torch.cat(indices, dim=1).to(device=device, dtype=torch.long),
            torch.cat(coefficients, dim=1).to(device=device, dtype=dtype),
            torch.cat(order).to(device=device))


@torch.compiler.disable
def camera_geometry(visual, grid_thw, share):
    grid = tuple(tuple(x) for x in grid_thw.detach().reshape(-1,3).cpu().tolist())
    weight = visual.pos_embed.weight
    key = (grid, grid_thw.device, weight.dtype, share)
    if getattr(visual, "_lingbot_camera_key", None) != key:
        _, rope, cu, splits, longest = visual.preprcess_grid_thw(grid_thw)
        plan = interpolation_plan(grid, visual.num_grid_per_side, visual.spatial_merge_size,
                                  grid_thw.device, weight.dtype, share)
        visual._lingbot_camera_geometry = (rope, cu, splits, longest, plan)
        visual._lingbot_camera_key = key
    return visual._lingbot_camera_geometry


def interpolate_current_weights(embedding, plan):
    ids, factors, order = plan
    corners = embedding(ids) * factors[:, :, None]
    positions = corners[0] + corners[1] + corners[2] + corners[3]
    return positions.index_select(0, order)


# Preserve eager BF16 multiplication and all three intermediate addition roundings.
interpolate_eager = torch.compiler.disable(interpolate_current_weights)
