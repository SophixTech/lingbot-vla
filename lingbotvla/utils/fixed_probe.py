"""Read-only fingerprints for the first real training microbatch, opt-in only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def fingerprint(value):
    h = hashlib.sha256()
    unknown = []
    def add(v, path):
        if isinstance(v, torch.Tensor):
            x = v.detach().cpu().contiguous()
            h.update(f'tensor:{x.dtype}:{tuple(x.shape)}:'.encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            x = np.ascontiguousarray(v)
            h.update(f'ndarray:{x.dtype}:{x.shape}:'.encode()); h.update(x.tobytes())
        elif isinstance(v, Image.Image):
            h.update(f'image:{v.mode}:{v.size}:'.encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            h.update(b'dict:')
            for k in sorted(v, key=str):
                add(str(k), path); add(v[k], path + '.' + str(k))
        elif isinstance(v, (list, tuple)):
            h.update(f'{type(v).__name__}:{len(v)}:'.encode())
            for i, x in enumerate(v): add(x, f'{path}[{i}]')
        elif v is None or isinstance(v, (str, int, float, bool)):
            h.update((type(v).__name__ + ':' + repr(v)).encode())
        else:
            unknown.append(f'{path}:{type(v).__name__}')
            h.update(('unsupported:' + type(v).__name__).encode())
    add(value, '$')
    return {'sha256': h.hexdigest(), 'unsupported': unknown}


def describe(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        v = value.detach().float()
        return {'shape': list(v.shape), 'mean': v.mean().item() if v.numel() else None,
                'sha256': fingerprint(value)['sha256']}
    if isinstance(value, (float, int)):
        return value
    return {'type': type(value).__name__}


def write(folder, rank, record):
    path = Path(folder) / f'fixed_probe.r{rank}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
