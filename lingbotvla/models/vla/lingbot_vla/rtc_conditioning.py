"""Optional action inpainting for offline Real Time Chunking experiments."""

import torch


def prepare_rtc_conditioning(noise, known_actions, known_mask):
    """Validate a normalized action constraint and keep one fixed noise sample."""
    if known_actions is None and known_mask is None:
        return None
    if known_actions is None or known_mask is None:
        raise ValueError("RTC requires both known_actions and known_mask")
    if known_actions.shape != noise.shape or known_mask.shape != noise.shape:
        raise ValueError("RTC action and mask shapes must match sampled actions")
    if known_mask.dtype != torch.bool:
        raise ValueError("RTC known_mask must be boolean")
    if known_actions.device != noise.device or known_mask.device != noise.device:
        raise ValueError("RTC constraints must be on the action device")
    if not torch.isfinite(known_actions).all():
        raise ValueError("RTC known_actions must be finite")
    return known_actions.to(dtype=noise.dtype), known_mask, noise.clone()


def apply_rtc_conditioning(x_t, time, conditioning):
    """Put known actions on the straight flow path at time t (noise=1, data=0)."""
    if conditioning is None:
        return x_t
    known_actions, known_mask, fixed_noise = conditioning
    t = time.to(dtype=x_t.dtype).clamp(0, 1)
    known_path = t * fixed_noise + (1 - t) * known_actions
    return torch.where(known_mask, known_path, x_t)
