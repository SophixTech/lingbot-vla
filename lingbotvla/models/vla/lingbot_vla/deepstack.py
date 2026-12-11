"""Align dense DeepStack features with the camera-token part of the prefix."""
import torch
from torch.nn import functional as F


def camera_tokens(features, use_boundaries):
    # [batch, camera, patch, hidden]. Boundary tokens keep the hidden state.
    if use_boundaries:
        features = F.pad(features, (0, 0, 1, 1))
    return features.flatten(1, 2)


def add_camera_tokens(hidden, mask, features):
    length = features.shape[1]
    camera = hidden[:, :length]
    features = features.to(device=hidden.device, dtype=hidden.dtype)
    active = mask[:, :length, None]
    return torch.cat((torch.where(active, camera + features, camera), hidden[:, length:]), dim=1)
