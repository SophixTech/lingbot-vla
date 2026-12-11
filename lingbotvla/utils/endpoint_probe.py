"""Persist a small real microbatch and evaluate it only after training timing."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import torch

KEYS = ('images', 'img_masks', 'state', 'lang_tokens', 'lang_masks', 'actions',
        'joint_mask', 'action_is_pad', 'action_loss_mask', 'image_grid_thw',
        'depth_targets', 'future_depth_targets', 'future_video_targets',
        'future_video_cls_targets', 'future_video_current_patch')
CACHE = ('pos_embeds', 'position_embeddings', 'cu_seqlens', 'visual_split_sizes', 'visual_max_seqlen')

def probe_path(directory, rank):
    root = (Path(os.environ['LANE']) / 'disposable').resolve()
    p = Path(directory).resolve()
    if not p.is_relative_to(root):
        raise ValueError('VLA_ENDPOINT_PROBE_DIR must be within $LANE/disposable')
    p.mkdir(parents=True, exist_ok=True)
    return p / f'endpoint_input.r{rank}.pt'

def atomic_save(obj, path):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='endpoint-tmp-', suffix='.pt')
    os.close(fd)
    try:
        torch.save(obj, name)
        # Do not overwrite a probe already created by another run.
        try: os.link(name, path)
        except FileExistsError: pass
    finally: os.unlink(name)

def capture(directory, rank, kwargs):
    path = probe_path(directory, rank)
    if path.exists(): return
    actions = kwargs['actions']
    batch = actions.shape[0]
    count = min(2, batch)
    images = kwargs['images']
    if images.ndim < 4 or images.shape[0] != batch:
        raise ValueError(f'unknown images batch layout: {tuple(images.shape)} for B={batch}')
    nimages = images.shape[1]
    sample = {}
    for name in KEYS:
        value = kwargs.get(name)
        if value is None: sample[name] = None; continue
        if not torch.is_tensor(value): raise ValueError(f'unknown endpoint input {name}: {type(value)}')
        # Qwen3 grids may be flattened [B*N, 3], unlike all other arguments.
        if name == 'image_grid_thw' and value.ndim == 2 and value.shape == (batch*nimages, 3):
            value = value[:count*nimages]
        elif value.ndim > 0 and value.shape[0] == batch:
            value = value[:count]
        else:
            raise ValueError(f'unknown endpoint layout {name}: {tuple(value.shape)} for B={batch}')
        sample[name] = value.detach().cpu().clone()
    # Dedicated CPU generator and explicit time preserve all training RNG streams.
    gen = torch.Generator(device='cpu').manual_seed(20261209 + rank)
    sample['noise'] = torch.randn(sample['actions'].shape, generator=gen, dtype=torch.float32).to(sample['state'].dtype)
    sample['time'] = torch.full((count,), 0.5, dtype=sample['state'].dtype)
    atomic_save({'schema':1, 'rank':rank, 'source_batch':batch, 'probe_batch':count, 'kwargs':sample}, path)

def compare_video_targets(directory, rank, future, current):
    """Compare the first two teacher targets to the retained real probe on CPU."""
    path = probe_path(directory, rank)
    if not path.exists():
        return None
    reference = torch.load(path, map_location='cpu', weights_only=True)['kwargs']
    comparisons = {}
    for name, value in [('future_video_targets', future), ('future_video_current_patch', current)]:
        target = reference.get(name)
        if value is None or target is None or value[:len(target)].shape != target.shape:
            continue
        ref = target.float().flatten(1)
        new = value[:len(target)].detach().cpu().float().flatten(1)
        diff = new - ref
        comparisons[name] = {
            'relative_l2': (diff.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)).tolist(),
            'cosine': torch.nn.functional.cosine_similarity(new, ref).tolist(),
            'max_abs': diff.abs().amax(dim=1).tolist(),
        }
    return comparisons


def evaluate(directory, rank, output_dir, model, step):
    path = probe_path(directory, rank)
    raw = path.read_bytes()
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if obj['rank'] != rank: raise ValueError('probe rank mismatch')
    kw = {k: v.cuda(non_blocking=False) if torch.is_tensor(v) else v for k,v in obj['kwargs'].items()}
    # This cache is calculated for training B; clear it before the smaller eval.
    caches=[]
    for module in model.modules():
        if all(hasattr(module,k) for k in CACHE):
            caches.append((module, [getattr(module,k) for k in CACHE]))
            for k in CACHE: setattr(module,k,None)
    try:
        with torch.no_grad():
            outputs = model(**kw)
        losses = outputs[6]['batch_mean_losses'].float().cpu().tolist()
        video = outputs[4]
        result = {'schema':1, 'step':step, 'rank':rank, 'input_sha256':hashlib.sha256(raw).hexdigest(),
                  'probe_batch':obj['probe_batch'], 'per_sample_action_loss':losses,
                  'action_loss':float(outputs[1]), 'video_loss':float(video),
                  'total_loss':float(outputs[0]), 'training_mode':model.training,
                  'note':'fixed flow-matching noise/time and teacher targets; video loss is configured weighted objective'}
        p = Path(output_dir)/f'endpoint_probe.r{rank}.json'
        fd, name = tempfile.mkstemp(dir=p.parent, prefix='.endpoint-result-')
        try:
            with os.fdopen(fd,'w') as f: json.dump(result,f,indent=2,allow_nan=False)
            os.replace(name,p)
        finally:
            if os.path.exists(name): os.unlink(name)
    finally:
        for module, values in caches:
            for k, v in zip(CACHE, values): setattr(module,k,v)
