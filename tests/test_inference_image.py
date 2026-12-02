import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import torch

from inference import ModelConfig, denoise_image


class DenoiseImageTest(unittest.TestCase):
    def test_stack_keeps_z_order_and_projected_rerun_replaces_its_outputs(self):
        planes = np.arange(6 * 8 * 16, dtype=np.uint16).reshape(6, 8, 16)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.tif"
            tifffile.imwrite(source, planes, photometric="minisblack")
            output = source.with_name("pred_sample.tif")
            config = ModelConfig({"depth": 1, "max_proj": 0})
            model = torch.nn.Identity()
            device = torch.device("cpu")

            np.testing.assert_array_equal(denoise_image(source, config, model, device), planes)
            for z, plane in enumerate(planes, start=1):
                np.testing.assert_array_equal(tifffile.imread(output / f"z_{z}.tif"), plane)

            (output / "notes.txt").write_text("keep")
            config.max_proj = 1
            projection = planes.max(axis=0)
            np.testing.assert_array_equal(denoise_image(source, config, model, device), projection)
            np.testing.assert_array_equal(tifffile.imread(output / "sample.tif.tif"), projection)
            self.assertFalse(list(output.glob("z_*.tif")))
            self.assertEqual((output / "notes.txt").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
