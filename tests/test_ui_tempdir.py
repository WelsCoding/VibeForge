"""Tests for ``modules.ui_tempdir.save_pil_to_file``.

Regression: saving an image that was not already saved to disk (e.g. the
partial results of an interrupted generation) into the configured ``temp_dir``
failed with ``FileNotFoundError`` when that directory did not exist yet -
``os.makedirs`` was only called in the fallback ``cache_dir`` branch. The
``temp_dir`` option defaults to ``<repo>/tmp``, which is not created anywhere
at startup, so interrupted runs showed an empty gallery on a fresh checkout.

Run with::

    python tests/run_tests.py -k ui_tempdir
"""

import ast
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def save_pil_to_file():
    """Load ``modules.ui_tempdir.save_pil_to_file`` with a stubbed ``shared``.

    The module itself imports the whole backend, which these hermetic tests do
    not need - the function only relies on ``shared.opts.temp_dir``,
    ``shared.demo`` (passed to ``register_tmp_file``) and PIL, so it is
    extracted from the source and given stubs for those.
    """
    source = (ROOT / "modules" / "ui_tempdir.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "save_pil_to_file":
            module = ast.Module(body=[node], type_ignores=[])
            shared = SimpleNamespace(opts=SimpleNamespace(temp_dir=""), demo=None)
            namespace = {
                "os": os,
                "tempfile": tempfile,
                "Image": Image,
                "PngImagePlugin": PngImagePlugin,
                "shared": shared,
                "register_tmp_file": lambda *args: None,
            }
            exec(compile(module, "modules/ui_tempdir.py", "exec"), namespace)
            return namespace["save_pil_to_file"], shared
    raise AssertionError("save_pil_to_file not found in modules/ui_tempdir.py")


@pytest.fixture()
def image():
    return Image.new("RGB", (8, 8), (128, 64, 32))


def test_saves_into_not_yet_existing_temp_dir(save_pil_to_file, image, tmp_path):
    fn, shared = save_pil_to_file
    temp_dir = tmp_path / "tmp"  # does not exist yet, like on a fresh checkout
    shared.opts.temp_dir = str(temp_dir)

    filename = fn(image)

    assert Path(filename).is_file()
    assert Path(filename).parent == temp_dir
    with Image.open(filename) as saved:
        assert saved.size == image.size


def test_saves_into_not_yet_existing_cache_dir(save_pil_to_file, image, tmp_path):
    fn, shared = save_pil_to_file
    shared.opts.temp_dir = ""
    cache_dir = tmp_path / "cache"

    filename = fn(image, cache_dir=str(cache_dir))

    assert Path(filename).is_file()
    assert Path(filename).parent == cache_dir


def test_already_saved_image_is_not_copied_to_temp_dir(save_pil_to_file, tmp_path):
    fn, shared = save_pil_to_file
    temp_dir = tmp_path / "tmp"
    shared.opts.temp_dir = str(temp_dir)

    saved = tmp_path / "saved.png"
    Image.new("RGB", (4, 4)).save(saved)
    image = Image.new("RGB", (4, 4))
    image.already_saved_as = str(saved)

    filename = fn(image)

    assert filename.startswith(f"{saved}?")
    assert not temp_dir.exists()
