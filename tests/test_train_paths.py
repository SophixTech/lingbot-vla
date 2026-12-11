import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from lingbotvla.data.dataset import build_vla_dataset
from lingbotvla.data.vla_data.train_paths import resolve_train_paths

class TrainPathsTest(unittest.TestCase):
    def test_concatenation_and_options(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for name in ['a', 'b']:
                root=Path(d)/name
                (root/'meta').mkdir(parents=True)
                (root/'meta/info.json').write_text(json.dumps({'fps':30,'total_frames':2,'features':{}}))
                paths.append(str(root))
            data=SimpleNamespace(train_paths=paths, train_path='ignored', data_name='package_a2d', robot_config_root='configs/robot_configs', chunk_size=50, prompt_type='global', use_future_image=True, norm_stats_file='shared.json')
            with patch('lingbotvla.data.dataset.VLADataset', side_effect=[[10,11],[20,21,22]]) as ctor:
                result=build_vla_dataset(data,None,None,None,use_depth_align=True)
            self.assertEqual([result[i] for i in range(len(result))],[10,11,20,21,22])
            for call,path in zip(ctor.call_args_list,paths):
                self.assertEqual(call.kwargs['repo_id'],path)
                self.assertEqual(call.kwargs['dataset_config'].norm_stats_file,'shared.json')
                self.assertTrue(call.kwargs['use_future_image'])
                self.assertTrue(call.kwargs['use_depth_align'])
            self.assertEqual(data.train_path,'ignored')
            self.assertEqual(result.training_sources[1]['fraction'],0.6)
            with self.assertRaises(ValueError):
                resolve_train_paths(SimpleNamespace(train_paths=[paths[0],paths[0]]))
