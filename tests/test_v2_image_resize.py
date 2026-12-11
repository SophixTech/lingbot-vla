import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.transforms.v2 import Resize

from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server


class ImageResizeTest(unittest.TestCase):
    def test_camera_pixels_match_training_and_preserve_float_input(self):
        server = LingbotVLAv2Server.__new__(LingbotVLAv2Server)
        server.data_config = SimpleNamespace(img_size=8)
        camera_names = ["top", "wrist"]
        server.vla = SimpleNamespace(feature_transform=SimpleNamespace(org_features={"images": camera_names}))
        rng = np.random.default_rng(42)
        raw = rng.integers(0, 256, size=(19, 27, 3), dtype=np.uint8)
        observation = {"top": raw, "wrist": raw.astype(np.float32) + 0.25}
        resize = Resize((8, 8))
        expected = {k: resize(torch.from_numpy(v).permute(2, 0, 1).contiguous()) for k, v in observation.items()}

        server.resize_image(observation)

        for name in camera_names:
            torch.testing.assert_close(observation[name], expected[name], rtol=0, atol=0)
