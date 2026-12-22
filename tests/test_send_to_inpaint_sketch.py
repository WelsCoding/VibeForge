"""Tests for the "send to inpaint sketch" button below the generated images.

Run with::

    python tests/run_tests.py -k send_to_inpaint_sketch
"""

import asyncio
import sys
import types
from pathlib import Path

import gradio as gr
import pytest
from PIL import Image

from backend.args import args as _backend_args

_backend_args.cpu = True

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def webui():
    """The modules that build and wire the buttons, without starting the WebUI."""
    from modules import shared, shared_cmd_options

    with pytest.MonkeyPatch.context() as patch:
        # test_regressions.py leaves a stripped-down stand-in behind in shared.cmd_opts
        patch.setattr(shared, "cmd_opts", shared_cmd_options.cmd_opts)

        if shared.opts is None:  # the lightweight options part of WebUI startup
            if not hasattr(shared.cmd_opts, "disable_preset"):
                shared.cmd_opts.disable_preset = []
            from modules import options, shared_options

            shared.options_templates = shared_options.options_templates
            shared.opts = options.Options(shared_options.options_templates, shared_options.restricted_opts)

        # processing first, as the application does, to avoid the images/upscaler import cycle
        import modules.processing  # noqa: F401
        from modules import infotext_utils, scripts, ui_common

        yield types.SimpleNamespace(infotext_utils=infotext_utils, scripts=scripts, ui_common=ui_common)


@pytest.mark.parametrize("tabname", ["txt2img", "img2img", "extras"])
def test_button_sits_between_send_to_inpaint_and_send_to_extras(webui, monkeypatch, tabname):
    bindings = []
    monkeypatch.setattr(webui.infotext_utils, "registered_param_bindings", bindings)
    monkeypatch.setattr(webui.scripts, "scripts_txt2img", types.SimpleNamespace(paste_field_names=[]))
    monkeypatch.setattr(webui.scripts, "scripts_img2img", types.SimpleNamespace(paste_field_names=[]))

    with gr.Blocks() as demo:
        panel = webui.ui_common.create_output_panel(tabname, "outputs")

    row = next(block for block in demo.blocks.values() if getattr(block, "elem_id", None) == f"image_buttons_{tabname}")
    send_to = [child.elem_id for child in row.children if "_send_to_" in child.elem_id]
    assert send_to == [f"{tabname}_send_to_{destination}" for destination in ("img2img", "inpaint", "inpaint_sketch", "extras")]

    binding = next(binding for binding in bindings if binding.tabname == "inpaint_sketch")
    assert binding.paste_button.elem_id == f"{tabname}_send_to_inpaint_sketch"
    assert binding.paste_button.value == "\U0001f58c\ufe0f"  # paintbrush
    assert binding.source_image_component is panel.gallery


def test_inpaint_sketch_canvas_is_registered_with_its_paint_layer():
    source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
    assert 'add_paste_fields("inpaint_sketch", inpaint_color_sketch.background, img2img_paste_fields, override_settings, foreground=inpaint_color_sketch.foreground)' in source


def test_click_puts_the_image_on_the_canvas_with_a_blank_paint_layer(webui, monkeypatch):
    from gradio.state_holder import SessionState

    from modules_forge.forge_canvas.canvas import LogicalImage

    infotext_utils = webui.infotext_utils
    monkeypatch.setitem(sys.modules, "modules.ui", types.ModuleType("modules.ui"))  # add_paste_fields() imports it
    monkeypatch.setattr(infotext_utils, "paste_fields", {})

    with gr.Blocks() as demo:
        gallery = gr.Gallery(type="pil")
        width, height = gr.Slider(), gr.Slider()
        background, foreground = LogicalImage(numpy=False), LogicalImage(numpy=False)
        button = gr.Button()

        infotext_utils.add_paste_fields("inpaint_sketch", background, [(width, "Size-1"), (height, "Size-2")], foreground=foreground)
        infotext_utils._connect_paste_params_buttons(infotext_utils.ParamBinding(paste_button=button, tabname="inpaint_sketch", source_image_component=gallery))

    # like "send to inpaint", it leaves Width and Height alone
    send = next(fn for fn in demo.fns.values() if background in fn.outputs)
    assert send.outputs == [background, foreground]

    # one browser session: gradio may replace components in it, depending on what a handler returns
    session = SessionState(demo)

    def click(gallery_value):
        return asyncio.run(demo.postprocess_data(send, send.fn(gallery_value), session))

    nothing_to_send = click(None)
    # must still work after a click on an empty gallery: had that returned gr.skip(),
    # gradio would have rebuilt the canvas with numpy=True and this would raise TypeError
    image, paint = click([(Image.new("RGB", (8, 8), "red"), None)])

    assert image.startswith("data:image/png;base64,")
    assert paint is None
    assert nothing_to_send == [None, None]  # an empty gallery clears the canvas, like the other "send to" buttons
