"""Workspace quick-saves, independent of generation/output save settings."""

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


def prepare_workspace(folder):
    folder = folder.strip()
    if folder:
        Path(folder).expanduser().mkdir(parents=True, exist_ok=True)


def save_workspace_folder(folder):
    """Create the selected folder and persist its path in WebUI settings."""
    folder = str(folder or "").strip()
    prepare_workspace(folder)

    from modules import shared

    if shared.opts.set("workspace_folder", folder):
        shared.opts.save(shared.config_filename)


def quick_save(gallery, folder, index):
    if not folder.strip():
        logger.warning("Workspace quick-save skipped: no workspace folder selected.")
        return
    if not gallery or not isinstance(index, int) or not 0 <= index < len(gallery):
        logger.warning("Workspace quick-save skipped: the displayed image is not in the output gallery.")
        return

    directory = Path(folder.strip()).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    number = max((int(p.stem) for p in directory.iterdir() if re.fullmatch(r"[0-9]+", p.stem) and p.is_file()), default=0) + 1
    image = gallery[index][0]
    # Gallery preprocessing supplies PIL images. Always save losslessly as PNG,
    # retaining text metadata (including generation parameters) when available.
    from PIL.PngImagePlugin import PngInfo

    metadata = PngInfo()
    for key, value in image.info.items():
        if isinstance(value, str):
            metadata.add_text(key, value)
    while True:
        target = directory / f"{number}.png"
        try:
            stream = target.open("xb")
        except FileExistsError:
            number += 1
            continue
        try:
            with stream:
                image.save(stream, format="PNG", pnginfo=metadata)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        logger.info("Workspace quick-save: %s", target)
        return
