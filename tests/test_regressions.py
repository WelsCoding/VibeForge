"""Regression tests for the sync + feature work.

Covers the pieces that are pure logic (no GPU, no checkpoint):

* ``backend.loader.replace_state_dict`` dispatching ``qwen3vl_4b`` / ``qwen3vl_8b``
  by the merger width, so ``flux-2-klein-9b`` can be loaded next to a separate
  Qwen3-VL text encoder file (the ``2560`` assertion bug),
* the doubled UI image dimension limits,
* that ERNIE-Image is still a registered architecture.

Run with::

    python tests/run_tests.py
"""

import types

import torch

from backend.args import args as _backend_args

_backend_args.cpu = True


def _fake_guess():
    return types.SimpleNamespace(
        vae_key_prefix=["vae."],
        text_encoder_key_prefix=["text_encoders."],
    )


def _replace(asd):
    from backend.loader import replace_state_dict

    sd = {}
    replace_state_dict(sd, asd, {}, _fake_guess(), "model.safetensors")
    return sd


def _qwen3vl_state(width: int):
    return {
        "model.visual.deepstack_merger_list.0.norm.weight": torch.zeros(1),
        "model.visual.merger.linear_fc2.weight": torch.zeros(width, 16),
    }


def test_qwen3vl_4b_is_dispatched_by_merger_width():
    sd = _replace(_qwen3vl_state(2560))

    assert "text_encoders.qwen3vl_4b.transformer.model.visual.merger.linear_fc2.weight" in sd
    assert not any(key.startswith("text_encoders.qwen3vl_8b.") for key in sd)


def test_qwen3vl_8b_is_dispatched_by_merger_width():
    # 9B (flux-2-klein-9b) uses the 8B text encoder; the old code hard-asserted 2560
    sd = _replace(_qwen3vl_state(3584))

    assert "text_encoders.qwen3vl_8b.transformer.model.visual.merger.linear_fc2.weight" in sd
    assert not any(key.startswith("text_encoders.qwen3vl_4b.") for key in sd)


def test_ui_image_dimensions_are_doubled():
    import re

    source = open("modules/ui.py", encoding="utf-8").read()
    for elem_id in ("txt2img_width", "txt2img_height", "img2img_width", "img2img_height"):
        match = re.search(rf'gr\.Slider\(([^)]*elem_id="{elem_id}")', source)
        assert match is not None, elem_id
        assert "maximum=4096" in match.group(1), f"{elem_id} is not 4096 yet"


def test_preset_dimension_sliders_are_doubled():
    import modules_forge.presets as presets

    options = {}
    templates = {}

    class FakeOptionInfo:
        def __init__(self, default=None, label=None, component=None, kwargs=None):
            self.default = default
            self.label = label
            self.kwargs = kwargs or {}

    class FakeOptionRow:
        pass

    options["OptionInfo"] = FakeOptionInfo
    options["OptionRow"] = FakeOptionRow
    options["Dropdown"] = object
    options["Slider"] = object
    options["options_section"] = lambda section, options_dict: dict(options_dict)

    import modules.shared as modules_shared

    modules_shared.cmd_opts = types.SimpleNamespace(disable_preset=[])

    import modules.options as modules_options

    saved = {name: getattr(modules_options, name, None) for name in ("OptionInfo", "OptionRow", "Dropdown", "Slider", "options_section")}
    try:
        for name, value in options.items():
            setattr(modules_options, name, value)
        presets.register(templates)
    finally:
        for name, value in saved.items():
            if value is not None:
                setattr(modules_options, name, value)

    dims = [info for info in templates.values() if isinstance(info, FakeOptionInfo) and info.label and ("Width" in info.label or "Height" in info.label)]
    assert dims, "no dimension sliders were registered"
    assert all(info.kwargs["maximum"] == 4096 for info in dims)


def test_ernie_image_is_still_registered():
    from huggingface_guess import model_list

    assert model_list.ErnieImage in model_list.models
    assert model_list.ErnieImage.huggingface_repo == "baidu/ERNIE-Image"

    from backend.loader import possible_models
    from backend.diffusion_engine.ernie import ErnieImage

    assert ErnieImage in possible_models


def test_ernie_dit_is_detected_from_state_dict_keys():
    from huggingface_guess import detection

    config = detection.detect_unet_config({"transformer.layers.0.mlp.linear_fc2.weight": torch.zeros(1)}, "transformer.")
    assert config == {"image_model": "ernie"}


def test_moss_image_is_still_registered():
    from huggingface_guess import model_list
    from backend.loader import possible_models
    from backend.diffusion_engine.moss_image import MOSSImage

    assert model_list.MOSSImage in model_list.models
    assert MOSSImage in possible_models
