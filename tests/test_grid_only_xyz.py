"""Tests for the "Only create grids for X/Y/Z Plot" setting; the model and the sampling are stubbed.

The WebUI is initialized in a subprocess, so that its global state does not leak into the other tests.

Run with::

    python tests/run_tests.py -k grid_only_xyz
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCRIPT = """
import sys
sys.argv = ["webui", "--cpu", "--no-prompt-history"]

from modules_forge.initialization import initialize_forge
initialize_forge()

from modules import initialize
initialize.imports()

from unittest.mock import MagicMock
import torch
from modules import processing, sd_models, shared

class Decoded(list):
    already_decoded = True

model = MagicMock()
model.is_wan = False
model.sd_checkpoint_info.name_for_extra = "stub"
model.sd_model_hash = "stub"
model.extra_generation_params = {}
model.model_config.ztsnr = False
model.get_prompt_lengths_on_ui = lambda prompt: (1, 75)
model.forge_objects.vae.latent_channels = 4
model.forge_objects_original.shallow_copy.return_value = model.forge_objects
model.forge_objects_after_applying_lora.shallow_copy.return_value = model.forge_objects
del model.fix_dimensions

sd_models.model_data.sd_model = model
sd_models.forge_model_reload = lambda: (model, False)
processing.sd_vae.get_loaded_vae_name = processing.sd_vae.get_loaded_vae_hash = lambda: None

saved_grids = []
processing.images.save_image = lambda *args, grid=False, **kwargs: saved_grids.append(1) if grid else None

Txt2Img = processing.StableDiffusionProcessingTxt2Img
Txt2Img.init = lambda self, *args: None
Txt2Img.setup_conds = lambda self: None
Txt2Img.sample = lambda self, seeds, **kwargs: Decoded(torch.zeros(3, self.height, self.width) for _ in seeds)

shared.opts.data.update(return_grid=True, grid_save=True)

def generate(only_xyz, xyz_pass):
    saved_grids.clear()
    shared.opts.data["grid_only_xyz"] = only_xyz
    p = Txt2Img(prompt="", negative_prompt="", seed=1, n_iter=3, batch_size=1, width=64, height=64, steps=1)
    if xyz_pass:
        p.is_xyz_pass = True
    processed = processing.process_images_inner(p)
    assert len(processed.infotexts) == len(processed.images)
    return len(processed.images), processed.index_of_first_image, len(saved_grids)

assert generate(False, False) == (4, 1, 1)  # default: the grid comes first
assert generate(True, False) == (3, 0, 0)
assert generate(True, True) == (4, 1, 1)  # the cells of a X/Y/Z Plot are unaffected
"""


def test_grid_only_xyz():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "modules_forge" / "packages")])}
    result = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
