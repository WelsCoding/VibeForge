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


def test_tokenizer_payload_is_not_vendored_twice():
    """The huge ``vocab.json`` / ``merges.txt`` pairs are shipped compressed.

    ``backend/huggingface/*.tokenizer.json.xz`` is decompressed at startup into
    ``<repo>/tokenizer/tokenizer.json`` (which ``.gitignore`` already excludes),
    so vendoring the plain BPE tables next to it only duplicates ~800k lines of
    Git history. MOSS-Image and Qwen-Image-2.1 rely purely on the compressed
    source; keep it that way.
    """
    import os

    from backend.huggingface import Token, sha256

    repos = [
        ("backend/huggingface/OpenMOSS-Team/MOSS-Image-SFT/tokenizer", Token.moss_compress, sha256.moss),
        ("backend/huggingface/Qwen/Qwen-Image-2.1/tokenizer", Token.qwen21_compress, sha256.qwen21),
    ]

    for directory, compressed, digest in repos:
        assert os.path.isfile(compressed), compressed
        assert digest, f"no sha256 guard for {compressed}"

        for name in ("vocab.json", "merges.txt"):
            assert not os.path.exists(os.path.join(directory, name)), f"{directory}/{name} is redundant"

        # only small *config* files may be tracked here; ``tokenizer.json`` is the
        # decompressed build artifact (gitignored) and may exist locally
        for name in os.listdir(directory):
            if name == "tokenizer.json":
                continue
            size = os.path.getsize(os.path.join(directory, name))
            assert size < 100_000, f"{directory}/{name} looks like vendored BPE data ({size} bytes)"


def test_tokenizer_payloads_are_excluded_from_git():
    """Decompressed tokenizers must never be committed."""
    import subprocess

    for path in (
        "backend/huggingface/OpenMOSS-Team/MOSS-Image-SFT/tokenizer/tokenizer.json",
        "backend/huggingface/Qwen/Qwen-Image-2.1/tokenizer/tokenizer.json",
    ):
        result = subprocess.run(["git", "check-ignore", "-q", path], capture_output=True)
        assert result.returncode == 0, f"{path} is not ignored by .gitignore"


def _decompress_tokenizers():
    """Materialise the gitignored ``tokenizer.json`` files the app unpacks at startup."""
    from backend.huggingface import process

    process()


def test_tokenizers_resolve_to_a_class_the_bundled_files_can_build():
    """The loader must never pick a class whose vocabulary files are absent.

    ``model_index.json`` names the *slow* class (``Qwen2Tokenizer``), but the BPE
    tables for MOSS-Image / Qwen-Image-2.1 are shipped compressed and decompressed
    into ``tokenizer.json`` only. Calling the slow class directly then fails with
    ``TypeError: expected str, bytes or os.PathLike object, not NoneType`` while
    opening ``vocab.json`` -- so it has to be resolved to the fast class.
    """
    import os

    import transformers

    from backend.loader import _resolve_tokenizer_class

    _decompress_tokenizers()

    cases = [
        ("OpenMOSS-Team/MOSS-Image-SFT", "Qwen2Tokenizer", "Qwen2TokenizerFast"),
        ("Qwen/Qwen-Image-2.1", "Qwen2Tokenizer", "Qwen2TokenizerFast"),
        # pipelines that ship their own vocab/merges keep the declared class
        ("Qwen/Qwen-Image", "Qwen2Tokenizer", "Qwen2Tokenizer"),
        ("krea/Krea-2-Raw", "Qwen2Tokenizer", "Qwen2Tokenizer"),
    ]

    for repo, declared, expected in cases:
        directory = os.path.join("backend", "huggingface", repo, "tokenizer")
        resolved = _resolve_tokenizer_class(transformers, declared, directory)
        assert resolved.__name__ == expected, f"{repo}: {declared} -> {resolved.__name__}"

        # and it actually builds from the bundled files
        tokenizer = resolved.from_pretrained(directory)
        assert len(tokenizer) > 1000


def test_moss_tokenizer_matches_the_ids_the_engine_hardcodes():
    """``moss_image_engine`` hardcodes the pad / image-pad ids; they must line up."""
    import transformers

    from backend.text_processing.moss_image_engine import MOSS_IMAGE_PAD

    _decompress_tokenizers()
    tokenizer = transformers.Qwen2TokenizerFast.from_pretrained("backend/huggingface/OpenMOSS-Team/MOSS-Image-SFT/tokenizer")

    # the engine pads with 248044 and marks image placeholders with 248056
    assert tokenizer("<|endoftext|>")["input_ids"] == [248044]
    assert tokenizer("<|image_pad|>")["input_ids"] == [MOSS_IMAGE_PAD]
    assert tokenizer("<|im_start|>")["input_ids"] == [248045]

    # the template the engine wraps prompts in must tokenize to whole special tokens
    template = "<|im_start|>user\na blue sky<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ids = tokenizer(template)["input_ids"]
    assert ids[0] == 248045 and 248046 in ids


def test_every_bundled_pipeline_tokenizer_loads():
    """Every local pipeline must be able to build its declared tokenizer."""
    import os

    from diffusers import DiffusionPipeline

    from backend.loader import load_huggingface_component

    _decompress_tokenizers()

    root = os.path.join("backend", "huggingface")
    for repo in ("OpenMOSS-Team/MOSS-Image-SFT", "Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image"):
        local_path = os.path.join(root, repo)
        config = DiffusionPipeline.load_config(local_path)
        for component, spec in config.items():
            if not (isinstance(spec, list) and len(spec) == 2 and component.startswith("tokenizer")):
                continue
            lib, cls_name = spec
            component_obj = load_huggingface_component(None, component, lib, cls_name, local_path, None)
            assert component_obj is not None
            assert len(component_obj) > 1000
