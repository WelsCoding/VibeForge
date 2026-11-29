"""Native aspect ratio / resolution picker for the txt2img and img2img dimension rows.

The button layout and the resolution math are ported from
``altoiddealer/--sd-webui-ar-plusplus`` (the fork that is known to work) so VibeForge no longer
needs an external extension for this.

* ``Offset`` mode (default): average the current Width/Height, offset both values to the wanted
  aspect ratio while keeping the total pixel count and round them to the precision.
* ``One Dimension`` mode: only change Width (or only Height), keeping the other value.
* The ``Lock`` button freezes the average so switching aspect ratios always uses the same base.
* Precision comes from the ``Resolution Step`` option, so the values stay model friendly.

Everything is plain Gradio (`ToolButton` + `click` events), no JavaScript is required for the
buttons themselves, which keeps it working with the API and with ``--gradio-auth``.
"""

from math import sqrt

import gradio as gr

from modules.ui_components import FormHTML, ToolButton

DEFAULT_ASPECT_RATIOS = [
    ("1:1", "Square"),
    ("4:3", "Television, Photography"),
    ("3:2", "Photography"),
    ("8:5", "Widescreen Displays"),
    ("16:9", "Widescreen Television"),
    ("21:9", "Ultrawide Cinematography"),
]

DEFAULT_RESOLUTIONS = [
    ((768, 768), "768"),
    ((1024, 1024), "1024"),
    ((1280, 1280), "1280"),
    ((1536, 1536), "1536"),
    ((2048, 2048), "2048"),
]

# Only characters that are covered by the fonts every OS ships with are used here,
# otherwise the buttons show empty boxes on some systems.
LOCK_OPEN_ICON = "\U0001f513"  # open padlock
LOCK_CLOSED_ICON = "\U0001f512"  # closed padlock
LANDSCAPE_ICON = "\u2194"  # ↔
PORTRAIT_ICON = "\u2195"  # ↕
OFFSET_ICON = "Offset"
ONE_DIMENSION_ICON = "1 Dim"
INFO_ICON = "\u2139"  # ℹ
INFO_CLOSE_ICON = "\u2715"  # ✕

DEFAULT_STATE = {"locked": False, "average": 0, "mode": "offset", "portrait": False}

# the range of the "Width"/"Height" sliders in modules/ui.py
MIN_DIMENSION = 64
MAX_DIMENSION = 4096

# diffusion models work on latents that are 1/8 of the resolution and most of them need the
# latent to be a multiple of 8 as well, so the pixel dimensions have to be multiples of 64
RECOMMENDED_DIMENSION_STEP = 64


# ---------------------------------------------------------------------------
# pure math helpers (mirroring the extension, unit tested in tests/)
# ---------------------------------------------------------------------------


def round_to_precision(value: float, precision: int) -> int:
    precision = max(1, int(precision))
    return int(round(value / precision) * precision)


def average_from_dimensions(width: int, height: int) -> int:
    width, height = int(width), int(height)
    average = (width + height) // 2
    if (width + height) % 2 != 0:
        average += 1
    return average


def _fit_to_megapixel(
    average: int, width: float, height: float, precision: int
) -> tuple[int, int]:
    pixel_count = width * height
    if pixel_count <= 0:
        value = round_to_precision(average, precision)
        return value, value

    scale = sqrt((average * average) / pixel_count)
    return round_to_precision(width * scale, precision), round_to_precision(
        height * scale, precision
    )


def dimensions_from_aspect_ratio(
    average: int, numerator, denominator, precision: int
) -> tuple[int, int]:
    """Offset mode: keep the average, offset width/height to match the aspect ratio."""
    doubled_average = average * 2
    parts = float(numerator) + float(denominator)

    width = round((float(numerator) / parts) * doubled_average)
    height = round((float(denominator) / parts) * doubled_average)

    if width <= 0:
        width = precision
    if height <= 0:
        height = precision

    return _fit_to_megapixel(average, width, height, precision)


def dimensions_from_aspect_ratio_one_dimension(
    ratio: float, width: int, height: int, precision: int, modify_width: bool
) -> tuple[int, int]:
    """One Dimension mode: only width (``modify_width``) or only height is changed to match ``ratio``."""
    width, height = float(width), float(height)

    if modify_width:
        width = height * ratio
    else:
        height = width / ratio

    return round_to_precision(width + precision / 2, precision), round_to_precision(
        height + precision / 2, precision
    )


def dimensions_for(
    aspect_ratio: str,
    width: int,
    height: int,
    precision: int,
    average: int,
    mode: str,
    portrait: bool,
) -> tuple[int, int]:
    """Resolve the new width/height for a button press."""
    numerator, denominator = (float(part) for part in aspect_ratio.split(":"))
    if portrait:
        numerator, denominator = denominator, numerator

    # never produce a dimension that is not a multiple of 64
    precision = working_precision(precision)

    if mode == "one_dimension":
        # a landscape ratio changes the width, a portrait ratio changes the height
        ratio = round(numerator / denominator, 2)
        modify_width = ratio >= 1.0

        if modify_width:
            new_width, new_height = dimensions_from_aspect_ratio_one_dimension(
                ratio, width, height, precision, modify_width=True
            )
        else:
            # modify the height, keeping the width of the current orientation
            new_width, new_height = dimensions_from_aspect_ratio_one_dimension(
                ratio, width, height, precision, modify_width=False
            )
    else:
        new_width, new_height = dimensions_from_aspect_ratio(
            average, numerator, denominator, precision
        )

    return clamp_dimensions(new_width, new_height, precision)


def working_precision(precision: int) -> int:
    """The rounding used by the buttons.

    ``64`` is enforced even when ``Resolution Step`` was lowered, so the dimensions are always
    multiples of 64. Larger steps are respected, and a step that is not a multiple of 64 is
    rounded up to the next multiple of 64.
    """
    precision = max(1, int(precision))
    if precision <= RECOMMENDED_DIMENSION_STEP:
        return RECOMMENDED_DIMENSION_STEP

    return -(-precision // RECOMMENDED_DIMENSION_STEP) * RECOMMENDED_DIMENSION_STEP


def clamp_dimensions(width: float, height: float, precision: int) -> tuple[int, int]:
    """Keep both values inside the range of the Width/Height sliders (64 .. 4096)."""
    precision = working_precision(precision)
    minimum = MIN_DIMENSION
    maximum = (MAX_DIMENSION // precision) * precision

    def clamp(value: float) -> int:
        return min(maximum, max(minimum, round_to_precision(value, precision)))

    return clamp(width), clamp(height)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


class AspectRatioPicker:
    """Aspect ratio and static resolution buttons that drive a width/height slider pair."""

    def __init__(self, width, height, is_img2img: bool, precision: int):
        self.prefix = "img2img" if is_img2img else "txt2img"
        self.precision = working_precision(precision)
        prefix = self.prefix

        # {"locked": bool, "average": int, "mode": "offset"/"one_dimension", "portrait": bool}
        self.state = gr.State(value=dict(DEFAULT_STATE))
        # a State has no label/elem_id, so it is not tracked by ui_loadsave - be explicit anyway
        self.state.do_not_save_to_config = True

        with gr.Column(elem_id=f"{prefix}_ar_container", elem_classes=["ar-picker"]):
            with gr.Row(elem_id=f"{prefix}_ar_row_tools", elem_classes=["ar-row"]):
                self.lock_button = ToolButton(
                    value=LOCK_OPEN_ICON,
                    elem_id=f"{prefix}_ar_lock",
                    tooltip=(
                        "Freeze/unfreeze the average resolution.\n"
                        "Unlocked: the average is taken from the current Width/Height.\n"
                        "Locked: the average stays fixed, recommended when clicking through many aspect ratios."
                    ),
                )
                self.portrait_button = ToolButton(
                    value=LANDSCAPE_ICON,
                    elem_id=f"{prefix}_ar_orientation",
                    tooltip=f"Switch between landscape {LANDSCAPE_ICON} and portrait {PORTRAIT_ICON} resolutions.",
                )
                self.mode_button = ToolButton(
                    value=OFFSET_ICON,
                    elem_id=f"{prefix}_ar_mode",
                    tooltip=(
                        "How the resolution is updated.\n"
                        "Offset: both Width and Height move away from the average resolution\n"
                        "1 Dim: only Width or only Height is changed"
                    ),
                )
                self.info_button = ToolButton(
                    value=INFO_ICON,
                    elem_id=f"{prefix}_ar_show_info",
                    tooltip="Show the information panel.",
                )
                self.hide_info_button = ToolButton(
                    value=INFO_CLOSE_ICON,
                    elem_id=f"{prefix}_ar_hide_info",
                    tooltip="Hide the information panel.",
                    visible=False,
                )

                self.average_display = gr.Number(
                    label="Current W/H Avg.",
                    value=0,
                    interactive=False,
                    precision=0,
                    elem_id=f"{prefix}_ar_average",
                )

            with gr.Row(
                elem_id=f"{prefix}_ar_row_aspect_ratio", elem_classes=["ar-row"]
            ):
                self.aspect_ratio_buttons = [
                    ToolButton(
                        value=ratio,
                        elem_id=f"{prefix}_ar_{ratio.replace(':', '_')}",
                        tooltip=comment,
                    )
                    for ratio, comment in DEFAULT_ASPECT_RATIOS
                ]

            with gr.Row(
                elem_id=f"{prefix}_ar_row_resolutions", elem_classes=["ar-row"]
            ):
                self.resolution_buttons = []
                for (res_width, res_height), label in DEFAULT_RESOLUTIONS:
                    self.resolution_buttons.append(
                        ToolButton(
                            value=label,
                            elem_id=f"{prefix}_ar_res_{label}",
                            tooltip=f"{res_width} x {res_height}",
                        )
                    )

            with gr.Column(
                visible=False, elem_id=f"{prefix}_ar_panel", elem_classes=["ar-panel"]
            ) as self.panel:
                FormHTML(
                    value=(
                        "<p><b>Offset</b> mode averages the current Width/Height, offsets both values to the "
                        "selected aspect ratio and rounds them to the precision shown below."
                        "<br><b>1 Dim</b> mode only changes Width or Height and keeps the other value."
                        f"<br>{LANDSCAPE_ICON}/{PORTRAIT_ICON} flips the aspect ratio, "
                        f"{LOCK_OPEN_ICON}/{LOCK_CLOSED_ICON} freezes the average resolution."
                        "<br>Both dimensions stay multiples of the precision below."
                        "</p>"
                    ),
                    elem_id=f"{prefix}_ar_info_text",
                )
                self.precision_box = gr.Number(
                    label="Rounding Precision (px, multiple of 64)",
                    value=self.precision,
                    interactive=False,
                    precision=0,
                    elem_id=f"{prefix}_ar_precision",
                )

        # ---------------------------------------------------------------
        # events
        # ---------------------------------------------------------------

        def update_average_display(state, current_width, current_height):
            state = dict(state or DEFAULT_STATE)
            if state.get("locked") and state.get("average"):
                return state["average"]
            return average_from_dimensions(current_width, current_height)

        for slider in (width, height):
            slider.change(
                update_average_display,
                inputs=[self.state, width, height],
                outputs=[self.average_display],
                show_progress="hidden",
            )

        # fill the average on page load so the value is not empty before the first interaction
        try:
            from gradio.context import Context

            if Context.root_block is not None:
                Context.root_block.load(
                    update_average_display,
                    inputs=[self.state, width, height],
                    outputs=[self.average_display],
                    show_progress="hidden",
                )
        except Exception:
            pass

        def toggle_lock(state, current_width, current_height):
            state = dict(state or DEFAULT_STATE)
            state["locked"] = not state.get("locked", False)
            if state["locked"]:
                state["average"] = average_from_dimensions(
                    current_width, current_height
                )
            else:
                state["average"] = 0
            icon = LOCK_CLOSED_ICON if state["locked"] else LOCK_OPEN_ICON
            return state, icon, state["average"]

        self.lock_button.click(
            toggle_lock,
            inputs=[self.state, width, height],
            outputs=[self.state, self.lock_button, self.average_display],
            show_progress="hidden",
        )

        def toggle_orientation(state):
            state = dict(state or DEFAULT_STATE)
            state["portrait"] = not state.get("portrait", False)
            icon = PORTRAIT_ICON if state["portrait"] else LANDSCAPE_ICON
            return state, icon

        self.portrait_button.click(
            toggle_orientation,
            inputs=[self.state],
            outputs=[self.state, self.portrait_button],
            show_progress="hidden",
        )

        def toggle_mode(state):
            state = dict(state or DEFAULT_STATE)
            state["mode"] = (
                "one_dimension" if state.get("mode", "offset") == "offset" else "offset"
            )
            icon = (
                ONE_DIMENSION_ICON if state["mode"] == "one_dimension" else OFFSET_ICON
            )
            return state, icon

        self.mode_button.click(
            toggle_mode,
            inputs=[self.state],
            outputs=[self.state, self.mode_button],
            show_progress="hidden",
        )

        self.info_button.click(
            lambda: [gr.update(visible=True), gr.update(visible=False)],
            None,
            [self.panel, self.hide_info_button],
            show_progress="hidden",
        )
        self.hide_info_button.click(
            lambda: [gr.update(visible=False), gr.update(visible=True)],
            None,
            [self.panel, self.info_button],
            show_progress="hidden",
        )

        def create_aspect_ratio_function(ratio):
            def on_click(state, current_width, current_height):
                state = dict(state or DEFAULT_STATE)
                average = (
                    average_from_dimensions(current_width, current_height)
                    if not state.get("locked")
                    else (
                        state.get("average")
                        or average_from_dimensions(current_width, current_height)
                    )
                )
                state["average"] = average
                new_width, new_height = dimensions_for(
                    ratio,
                    current_width,
                    current_height,
                    self.precision,
                    average,
                    state.get("mode", "offset"),
                    state.get("portrait", False),
                )
                return state, new_width, new_height, average

            return on_click

        for button, (ratio, _comment) in zip(
            self.aspect_ratio_buttons, DEFAULT_ASPECT_RATIOS
        ):
            button.click(
                create_aspect_ratio_function(ratio),
                inputs=[self.state, width, height],
                outputs=[self.state, width, height, self.average_display],
                show_progress="hidden",
            )

        def create_resolution_function(res_width, res_height):
            def on_click(state):
                state = dict(state or DEFAULT_STATE)
                average = average_from_dimensions(res_width, res_height)
                state["average"] = average
                return state, res_width, res_height, average

            return on_click

        for button, ((res_width, res_height), _label) in zip(
            self.resolution_buttons, DEFAULT_RESOLUTIONS
        ):
            button.click(
                create_resolution_function(res_width, res_height),
                inputs=[self.state],
                outputs=[self.state, width, height, self.average_display],
                show_progress="hidden",
            )
