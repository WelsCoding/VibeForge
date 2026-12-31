"""Tests for the "x/y" counter of the full size preview.

Also covers that the preview always starts on the first generated image after a
generation: the gallery component keeps whatever image was selected before when
a new batch arrives, so ``modules.ui.select_first_generated_image`` resets the
selection via a ``.then()`` after every txt2img/img2img submit.

Run with::

    python tests/run_tests.py -k preview_counter
"""

import ast
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_preview_counter_javascript():
    subprocess.run(["node", str(Path(__file__).with_name("preview_counter_test.cjs"))], check=True, cwd=ROOT)


@pytest.fixture(scope="module")
def select_first_generated_image():
    """Load ``modules.ui.select_first_generated_image`` without importing the UI.

    ``modules.ui`` pulls in the whole WebUI backend (torch, ...), which these
    hermetic tests do not need - the function only uses ``json`` and
    ``gr.update``, so it is extracted from the source and given a stub ``gr``.
    """
    source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "select_first_generated_image":
            module = ast.Module(body=[node], type_ignores=[])
            namespace = {"json": json, "gr": _StubGradio()}
            exec(compile(module, "modules/ui.py", "exec"), namespace)
            return namespace["select_first_generated_image"]
    raise AssertionError("select_first_generated_image not found in modules/ui.py")


class _StubGradio:
    @staticmethod
    def update(**kwargs):
        return kwargs


def _info(gallery_generated, index_of_first_image=0):
    return json.dumps({"gallery_generated": gallery_generated, "index_of_first_image": index_of_first_image})


def test_preview_starts_on_first_image_of_a_plain_batch(select_first_generated_image):
    update = select_first_generated_image(_info([True] * 20))
    assert update == {"selected_index": 0}


def test_preview_starts_on_first_generated_image_after_a_grid(select_first_generated_image):
    # a returned grid is gallery item 0 and does not count towards the batch
    update = select_first_generated_image(_info([False] + [True] * 20, index_of_first_image=1))
    assert update == {"selected_index": 1}


def test_preview_skips_masks_and_detected_maps(select_first_generated_image):
    update = select_first_generated_image(_info([True, False, True, False, False]))
    assert update == {"selected_index": 0}

    update = select_first_generated_image(_info([False, False, True, True]))
    assert update == {"selected_index": 2}


def test_preview_falls_back_to_index_of_first_image(select_first_generated_image):
    update = select_first_generated_image(_info([False, False], index_of_first_image=1))
    assert update == {"selected_index": 1}


def test_preview_reset_is_safe_without_generation_info(select_first_generated_image):
    for generation_info in ("", None, "not json", "{}"):
        update = select_first_generated_image(generation_info)
        assert update == {"selected_index": 0}, generation_info


def test_gallery_selection_is_reset_after_txt2img_and_img2img():
    source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")

    wiring = "event.then(fn=select_first_generated_image, inputs=[output_panel.generation_info], outputs=[output_panel.gallery])"
    assert source.count(wiring) == 2, "both the txt2img and img2img submit loops must reset the gallery selection"

    # and the reset must run after the generation info has been stored for the counter
    for tabname in ("txt2img", "img2img"):
        info_then = source.index(f"event.then(**{tabname}_gallery_info)")
        reset_then = source.index(wiring, info_then)
        assert info_then < reset_then
