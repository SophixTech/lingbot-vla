"""CPU checks for recipe overrides and the normalization file actually loaded."""
import json
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import patch

import torch
import yaml
from lingbotvla.utils.arguments import parse_args
from lingbotvla.data.vla_data.utils import FeatureTransform

@dataclass
class TrainOptions:
    save_steps: int = 5000
    enable_resume: bool = True
    sizes: List[int] = field(default_factory=lambda: [1])
    description: str = ''

@dataclass
class Options:
    train: TrainOptions = field(default_factory=TrainOptions)

class OverrideTests(unittest.TestCase):
    def test_cli_overrides_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'recipe.yaml'
            path.write_text(yaml.safe_dump({'train': {'save_steps': 5000, 'enable_resume': True, 'sizes': [1, 2]}}))
            for option in [['--train.save_steps', '10000'], ['--train.save_steps=10000']]:
                with patch.object(sys, 'argv', ['train', str(path), *option, '--train.enable_resume', 'false', '--train.sizes', '8', '16']):
                    result = parse_args(Options).train
                self.assertEqual(result.save_steps, 10000)
                self.assertFalse(result.enable_resume)
                self.assertEqual(result.sizes, [8, 16])
            with patch.object(sys, 'argv', ['train', str(path)]):
                self.assertEqual(parse_args(Options).train.sizes, [1, 2])

    def test_defaults_and_unknown_option(self):
        with patch.object(sys, 'argv', ['train']):
            self.assertEqual(parse_args(Options).train.save_steps, 5000)
        with patch.object(sys, 'argv', ['train', '--train.typo', '10']):
            with self.assertRaises(ValueError):
                parse_args(Options)

    def test_normalization_priority_and_missing_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for name, mean in [('robot', 1), ('data', 2), ('explicit', 3)]:
                p = root / (name + '.json')
                p.write_text(json.dumps({'norm_stats': {'action.arm.position': {'mean': [mean], 'std': [1]}}}))
                paths.append(str(p))
            robot = root / 'robot.yaml'
            robot.write_text(yaml.safe_dump({'states': [], 'actions': [{'action.arm.position': {'origin_keys': 'action', 'subtract_state': False}}], 'images': [], 'norm_stats': paths[0]}))
            def build(data_path, explicit=None):
                return FeatureTransform(str(robot), SimpleNamespace(norm_stats_file=data_path, norm_type=["{'arm.position': 'meanstd'}"], joints=["{'arm.position': 1}"], cameras=[]), SimpleNamespace(), None, norm_stats_path=explicit)
            for data_path, explicit, mean in [(None, None, 1), (paths[1], None, 2), (paths[1], paths[2], 3)]:
                transform = build(data_path, explicit)
                result = transform.normalizer.normalize({'action.arm.position': torch.tensor([float(mean)])})
                torch.testing.assert_close(result['action.arm.position'], torch.zeros_like(result['action.arm.position']))
            # A bad CLI path must fail, never silently select the robot default.
            with self.assertRaises(FileNotFoundError):
                build(str(root / 'missing.json'))

if __name__ == '__main__':
    unittest.main()
