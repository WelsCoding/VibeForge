"""Tests for the native aspect ratio picker and the canvas edit tools.

The canvas tools (clone / distort move / grow / shrink) live in JavaScript, so the math is
factored into small exported functions in ``modules_forge/forge_canvas/canvas.js`` and verified
here through Node.js. The tests are skipped when Node is not available.

The aspect ratio math is a port of ``altoiddealer/--sd-webui-ar-plusplus``; the expected values
below were produced with the extension's own implementation.

Run with::

    python tests/run_tests.py -k ui_features
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CANVAS_JS = ROOT / "modules_forge" / "forge_canvas" / "canvas.js"


# ---------------------------------------------------------------------------
# aspect ratio picker
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ar():
    """Import the picker.

    ``modules.ui_components`` pulls in the whole WebUI backend (torch, memory management, ...),
    which this hermetic test does not need - the picker only uses ``ToolButton``/``FormHTML``
    while building the UI, so they are stubbed for the import.
    """
    import sys
    import types

    stubbed = []
    if "modules.ui_components" not in sys.modules:
        try:
            import modules.ui_components  # noqa: F401
        except Exception:
            stub = types.ModuleType("modules.ui_components")
            stub.ToolButton = type("ToolButton", (), {})
            stub.FormHTML = type("FormHTML", (), {})
            sys.modules["modules.ui_components"] = stub
            stubbed.append("modules.ui_components")

    import modules.ui_aspect_ratio as module

    for name in stubbed:
        sys.modules.pop(name, None)

    return module


@pytest.mark.parametrize(
    "width, height, expected",
    [
        (1024, 1024, 1024),
        (512, 512, 512),
        (1025, 1024, 1025),
        (1000, 700, 850),
        (64, 64, 64),
    ],
)
def test_average_from_dimensions(ar, width, height, expected):
    assert ar.average_from_dimensions(width, height) == expected


@pytest.mark.parametrize(
    "ratio, expected",
    [
        # values taken from the --sd-webui-ar-plusplus extension (offset mode, 1024x1024, 64px)
        ("1:1", (1024, 1024)),
        ("4:3", (1152, 896)),
        ("3:2", (1280, 832)),
        ("8:5", (1280, 832)),
        ("16:9", (1344, 768)),
        ("21:9", (1536, 640)),
    ],
)
def test_offset_mode_matches_the_extension(ar, ratio, expected):
    assert ar.dimensions_for(ratio, 1024, 1024, 64, 1024, "offset", False) == expected


@pytest.mark.parametrize(
    "ratio, expected",
    [
        # "1 Dim" mode only changes the width and keeps the height (like the extension)
        ("1:1", (1024, 1024)),
        ("4:3", (1408, 1024)),
        ("3:2", (1536, 1024)),
        ("8:5", (1664, 1024)),
        ("16:9", (1856, 1024)),
        ("21:9", (2432, 1024)),
    ],
)
def test_one_dimension_mode_keeps_the_height(ar, ratio, expected):
    assert (
        ar.dimensions_for(ratio, 1024, 1024, 64, 1024, "one_dimension", False)
        == expected
    )


def test_one_dimension_mode_keeps_the_width_in_portrait(ar):
    # 16:9 flipped is 9:16, so the width of 1024 stays and the height is grown (no downscaling)
    assert ar.dimensions_for("16:9", 1024, 1024, 64, 1024, "one_dimension", True) == (
        1024,
        1856,
    )
    assert ar.dimensions_for("4:3", 1024, 1024, 64, 1024, "one_dimension", True) == (
        1024,
        1408,
    )


def test_portrait_swaps_the_aspect_ratio(ar):
    assert ar.dimensions_for("16:9", 1024, 1024, 64, 1024, "offset", False) == (
        1344,
        768,
    )
    assert ar.dimensions_for("16:9", 1024, 1024, 64, 1024, "offset", True) == (
        768,
        1344,
    )


def test_offset_mode_keeps_the_average_resolution(ar):
    # 512x768 has an average of 640, so 16:9 must stay close to 640 * 2 / 2 = 640
    width, height = ar.dimensions_for(
        "16:9", 512, 768, 64, ar.average_from_dimensions(512, 768), "offset", False
    )
    assert (width, height) == (832, 512)


def test_results_are_rounded_to_the_precision(ar):
    for precision in (8, 16, 32, 64, 128):
        for ratio in ("4:3", "16:9", "21:9"):
            width, height = ar.dimensions_for(
                ratio, 1024, 1024, precision, 1024, "offset", False
            )
            assert width % precision == 0, (precision, ratio, width)
            assert height % precision == 0, (precision, ratio, height)
            assert width >= 64 and height >= 64


def test_dimensions_stay_within_the_slider_range(ar):
    # the sliders allow 64..4096; the picker must never produce something outside of that
    for ratio in ("1:1", "4:3", "3:2", "8:5", "16:9", "21:9"):
        for average in (64, 128, 512, 1024, 2048, 4096):
            for portrait in (False, True):
                width, height = ar.dimensions_for(
                    ratio, average, average, 64, average, "offset", portrait
                )
                assert 64 <= width <= 4096, (ratio, average, width)
                assert 64 <= height <= 4096, (ratio, average, height)


def test_static_resolutions(ar):
    assert [label for _size, label in ar.DEFAULT_RESOLUTIONS] == [
        "768",
        "1024",
        "1280",
        "1536",
        "2048",
    ]

    for (width, height), label in ar.DEFAULT_RESOLUTIONS:
        assert width == height == int(label)


def test_working_precision_enforces_multiples_of_64(ar):
    # lowering "Resolution Step" must not produce dimensions that are not multiples of 64
    for precision in (1, 8, 16, 32, 64):
        assert ar.working_precision(precision) == 64
    assert ar.working_precision(128) == 128
    assert ar.working_precision(256) == 256
    # a step that is not a multiple of 64 is rounded up to one
    assert ar.working_precision(96) == 128


@pytest.mark.parametrize("precision", [8, 16, 32, 64, 128, 256])
def test_all_results_are_multiples_of_64(ar, precision):
    """Every button result must be usable by the models (both dimensions divisible by 64)."""
    for ratio in ("1:1", "4:3", "3:2", "8:5", "16:9", "21:9"):
        for mode in ("offset", "one_dimension"):
            for portrait in (False, True):
                width, height = ar.dimensions_for(
                    ratio, 1024, 768, precision, 900, mode, portrait
                )
                assert width % 64 == 0, (ratio, mode, precision, width)
                assert height % 64 == 0, (ratio, mode, precision, height)


def test_picker_is_registered_in_both_tabs():
    source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
    assert source.count("ui_aspect_ratio.AspectRatioPicker(") == 2
    assert "is_img2img=False" in source
    assert "is_img2img=True" in source
    # both pickers must be created inside the "dimensions" category, otherwise the sliders
    # they drive do not exist yet
    dimensions_block = source[source.index('elif category == "dimensions"') :]
    assert dimensions_block.index("AspectRatioPicker(") < dimensions_block.index(
        'elif category == "cfg"'
    )


# ---------------------------------------------------------------------------
# canvas edit tools
# ---------------------------------------------------------------------------

NODE = shutil.which("node")


def _run_node(script: str):
    result = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(
    NODE is None, reason="Node.js is required to test the canvas JavaScript"
)
def test_deform_sample_points():
    script = f"""
    const m = require({json.dumps(str(CANVAS_JS))});
    const out = {{
        clone: m.forgeDeformSamplePoint("clone", 40, 50, 40, 50, 1, 1, [3, 4]),
        grow: m.forgeDeformSamplePoint("grow", 50, 40, 40, 40, 1, 1, [0, 0]),
        growSoft: m.forgeDeformSamplePoint("grow", 50, 40, 40, 40, 0.25, 1, [0, 0]),
        shrink: m.forgeDeformSamplePoint("shrink", 50, 40, 40, 40, 1, 1, [0, 0]),
        growWeak: m.forgeDeformSamplePoint("grow", 50, 40, 40, 40, 1, 0.5, [0, 0]),
        toolCount: m.DEFORM_TOOLS.length,
    }};
    console.log(JSON.stringify(out));
    """
    out = _run_node(script)

    # clone copies from the offset source
    assert out["clone"] == [37, 46]
    # grow pushes the samples outwards (magnify), shrink pulls them inwards (pinch)
    assert out["grow"][0] < 50
    assert out["shrink"][0] > 50
    # weaker dab weight / brush opacity -> smaller deformation
    assert 50 > out["growSoft"][0] > out["grow"][0]
    assert 50 > out["growWeak"][0] > out["grow"][0]
    assert out["toolCount"] == 4


@pytest.mark.skipif(
    NODE is None, reason="Node.js is required to test the canvas JavaScript"
)
def test_deform_delta_accumulates():
    """Grow/Shrink must move pixels instead of stacking a shifted copy of the layer per dab."""
    script = f"""
    const m = require({json.dumps(str(CANVAS_JS))});
    const grow = m.forgeDeformDelta("grow", 40, 10, 0, 0, 1, 1);
    const shrink = m.forgeDeformDelta("shrink", 40, 10, 0, 0, 1, 1);
    const soft = m.forgeDeformDelta("grow", 40, 10, 0, 0, 0.5, 1);
    const weak = m.forgeDeformDelta("grow", 40, 10, 0, 0, 1, 0.5);
    const center = m.forgeDeformDelta("grow", 0, 0, 0, 0, 1, 1);
    // one dab pushes the pixel outwards, a whole stroke keeps going
    let total = 0;
    for (let i = 0; i < 10; i++) total += m.forgeDeformDelta("grow", 40, 0, 0, 0, 1, 1)[0];
    console.log(JSON.stringify({{grow, shrink, soft, weak, center, total}}));
    """
    out = _run_node(script)

    # grow pushes away from the center, shrink pulls towards it
    assert out["grow"][0] > 0
    assert out["shrink"][0] < 0
    assert out["grow"][1] != out["shrink"][1]
    # the brush falloff weight and the brush opacity scale the deformation
    assert 0 < out["soft"][0] < out["grow"][0]
    assert 0 < out["weak"][0] < out["grow"][0]
    # the brush center itself never moves
    assert out["center"] == [0, 0]
    # ten dabs are a real stroke, not a single nudge
    assert out["total"] > out["grow"][0] * 5


@pytest.mark.skipif(
    NODE is None, reason="Node.js is required to test the canvas JavaScript"
)
def test_move_displacement_accumulates():
    """Distort Move must move the pixels with the cursor for the whole stroke (Krita behaviour)."""
    script = f"""
    const m = require({json.dumps(str(CANVAS_JS))});
    // one dab of a hard brush (weight 1) at full opacity moves exactly with the cursor
    const first = m.forgeMoveDisplacement(0, 12, 1, 1);
    // the next dab of the same pixel continues from there instead of restarting
    const second = m.forgeMoveDisplacement(first, 12, 1, 1);
    // a soft brush edge only moves a fraction of the cursor per dab
    const soft = m.forgeMoveDisplacement(0, 12, 0.25, 1);
    const weak = m.forgeMoveDisplacement(0, 12, 1, 0.5);
    // ten dabs of 10px are a 100px move, not a single 10px smear
    let total = 0;
    for (let i = 0; i < 10; i++) total = m.forgeMoveDisplacement(total, 10, 1, 1);
    console.log(JSON.stringify({{first, second, soft, weak, total}}));
    """
    out = _run_node(script)

    assert out["first"] == 12
    assert out["second"] == 24
    assert out["total"] == 100
    assert out["soft"] == 3
    assert out["weak"] == 6


@pytest.mark.skipif(
    NODE is None, reason="Node.js is required to test the canvas JavaScript"
)
def test_brush_falloff_and_strength():
    script = f"""
    const m = require({json.dumps(str(CANVAS_JS))});
    const out = {{
        center: m.forgeBrushFalloff(0, 0),
        edge: m.forgeBrushFalloff(1, 0),
        halfwayHard: m.forgeBrushFalloff(0.5, 0),
        halfwaySoft: m.forgeBrushFalloff(0.5, 100),
        outside: m.forgeBrushFalloff(1.5, 0),
        strength: [m.forgeBrushStrength(0), m.forgeBrushStrength(50), m.forgeBrushStrength(100), m.forgeBrushStrength(200)],
    }};
    console.log(JSON.stringify(out));
    """
    out = _run_node(script)

    assert out["center"] == 1
    assert out["edge"] == 0
    assert out["outside"] == 0
    # softness makes the falloff fade out much earlier
    assert 0 < out["halfwaySoft"] < out["halfwayHard"] < 1
    assert out["strength"] == [0, 0.5, 1, 1]


def test_tools_are_only_enabled_for_the_inpaint_sketch_canvas():
    source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")

    canvases = re.findall(r"ForgeCanvas\((.*?)\)\n", source, re.S)
    tool_canvases = [line for line in canvases if "tools=True" in line]
    assert len(tool_canvases) == 1
    assert 'elem_id="inpaint_sketch"' in tool_canvases[0]
    # the regular inpaint tab must stay untouched
    assert 'elem_id="img2maskimg"' in source
    assert 'ForgeCanvas(elem_id="img2maskimg", contrast_scribbles=' in source


def test_toolbar_contains_the_new_tools_in_order():
    html = (ROOT / "modules_forge" / "forge_canvas" / "canvas.html").read_text(
        encoding="utf-8"
    )
    toolbar_start = html.index('class="forge-tool-group"')
    toolbar = html[toolbar_start:]

    order = [match for match in re.findall(r'data-tool="([a-z]+)"', toolbar)]
    assert order == ["clone", "move", "grow", "shrink", "brush"]

    # the group starts hidden and is only revealed for canvases with tools enabled
    assert 'id="toolGroup_forge_mixin" style="display: none"' in toolbar


def test_fixed_brush_size_is_enabled_by_default():
    source = (ROOT / "modules_forge" / "shared_options.py").read_text(encoding="utf-8")
    assert 'OptionInfo(True, "Fixed Brush Size")' in source


def test_browser_tab_title_is_diffusion_webui():
    source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
    assert 'title="Diffusion WebUI"' in source
    assert 'title="Stable Diffusion"' not in source

    notification = (ROOT / "javascript" / "notification.js").read_text(encoding="utf-8")
    assert 'new Notification("Diffusion WebUI"' in notification

    # progressbar.js restores the title from document.title, so it keeps working
    progressbar = (ROOT / "javascript" / "progressbar.js").read_text(encoding="utf-8")
    assert "originalAppTitle = document.title" in progressbar
