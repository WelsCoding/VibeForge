"""Tests for the "Do not create grids for regular generations" setting, and the batch handling of X/Y/Z Plot; the model and the sampling are stubbed.

The WebUI is initialized in a subprocess, so that its global state does not leak into the other tests.

Run with::

    python tests/run_tests.py -k grid_settings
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

def create(n_iter, batch_size):
    saved_grids.clear()
    return Txt2Img(prompt="a|b", negative_prompt="", seed=1, n_iter=n_iter, batch_size=batch_size, width=64, height=64, steps=1)

def summary(processed):
    return len(processed.images), processed.index_of_first_image, len(saved_grids)

def set_only_scripts(value):
    shared.opts.data["grid_only_scripts"] = value

# regular generation: the grid comes first, unless disabled
set_only_scripts(False)
assert summary(processing.process_images_inner(create(3, 1))) == (4, 1, 1)
set_only_scripts(True)
assert summary(processing.process_images_inner(create(3, 1))) == (3, 0, 0)

# the scripts themselves
from scripts import prompt_matrix, xyz_grid
processing.manage_model_and_prompt_cache = lambda p: None
processing.sd_samplers.fix_p_invalid_sampler_and_scheduler = lambda p: None
xyz_grid.refresh_loading_params_for_xyz_grid = lambda: None
for module in (prompt_matrix, xyz_grid):
    module.process_images = processing.process_images

def run_xyz(p):
    script = xyz_grid.Script()
    script.current_axis_options = xyz_grid.axis_options
    seed = next(i for i, x in enumerate(xyz_grid.axis_options) if x.label == "Seed")
    nothing = next(i for i, x in enumerate(xyz_grid.axis_options) if x.label == "Nothing")
    return script.run(p, seed, "1,2", [], nothing, "", [], nothing, "", [], True, True, False, False, False, False, False, 0, 0, False)

sizes = []
sample = Txt2Img.sample
Txt2Img.sample = lambda self, seeds, **kwargs: sizes.append(len(seeds)) or sample(self, seeds, **kwargs)

for value in (False, True):
    set_only_scripts(value)
    assert summary(prompt_matrix.PromptMatrix().run(create(1, 1), False, False, "positive", "comma", 0)) == (3, 1, 1)

    # one image per cell, whatever the batch settings are
    for n_iter, batch_size in ((1, 1), (3, 2)):
        sizes.clear()
        assert summary(run_xyz(create(n_iter, batch_size))) == (3, 1, 1)
        assert sizes == [1, 1]

# Wan uses the batch size as the number of frames
from backend.args import dynamic_args
model.is_wan = dynamic_args.wan = True
class Sampled(Exception): pass
def sample_wan(self, **kwargs):
    raise Sampled(self.batch_size)
Txt2Img.sample = sample_wan
p = create(1, 17)
p.is_xyz_pass = True
try:
    processing.process_images_inner(p)
except Sampled as e:
    assert e.args == (17,)
else:
    raise AssertionError
"""


def test_grid_settings():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "modules_forge" / "packages")])}
    result = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
