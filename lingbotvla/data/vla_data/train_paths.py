"""Validation for local multi-root VLA datasets."""
import json
from pathlib import Path

def resolve_train_paths(data_config):
    """An explicit list takes precedence over the legacy comma-separated string."""
    paths = getattr(data_config, 'train_paths', None)
    if paths is None:
        legacy = getattr(data_config, 'train_path', '')
        if not isinstance(legacy, str):
            raise ValueError('Use data.train_paths for a YAML list of dataset roots')
        paths = legacy.split(',')
    if not isinstance(paths, (list, tuple)) or not paths or any(not isinstance(p, str) or not p.strip() for p in paths):
        raise ValueError('Specify non-empty data.train_path or data.train_paths')
    paths = [str(Path(p.strip()).expanduser().resolve()) for p in paths]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate training dataset roots (including symlink aliases)')
    return paths


def validate_dataset_interfaces(paths):
    """Reject incompatible numeric layouts before constructing or sampling datasets."""
    reference = None
    for path in paths:
        meta_path = Path(path) / 'meta/info.json'
        if not meta_path.is_file():
            raise ValueError(f'{path}: expected a LeRobot root containing meta/info.json; use train/ if split')
        info = json.loads(meta_path.read_text())
        if info.get('total_frames', 0) <= 0:
            raise ValueError(f'{path}: empty training dataset')
        signature = {
            'fps': info['fps'],
            'robot_type': info.get('robot_type'),
            'features': {
                key: {field: value.get(field) for field in ('dtype', 'shape', 'names')}
                for key, value in info['features'].items()
                if value['dtype'] != 'video'
            },
            # Spatial resolution may vary: the processor resizes each camera.
            'cameras': sorted(key for key, value in info['features'].items() if value['dtype'] == 'video'),
        }
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError(f'{path}: robot/FPS/numeric feature layout/camera keys differ from the first dataset')


