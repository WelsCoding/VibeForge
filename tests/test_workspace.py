"""Hermetic workspace save tests, including real Gradio gallery preprocessing."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from modules.workspace import prepare_workspace, quick_save, save_workspace_folder


def gallery():
    first = Image.new("RGB", (3, 3), "red")
    second = Image.new("RGB", (3, 3), "blue")
    second.info["parameters"] = "test prompt, Seed: 42"
    return [(first, None), (second, None)]


def test_numbering_and_current_image(tmp_path):
    (tmp_path / "99.jpg").touch()
    (tmp_path / "100-preview.png").touch()
    quick_save(gallery(), str(tmp_path), 1)
    with Image.open(tmp_path / "100.png") as saved:
        assert saved.getpixel((0, 0)) == (0, 0, 255)
        assert saved.info["parameters"] == "test prompt, Seed: 42"
    quick_save(gallery(), str(tmp_path), 0)
    assert (tmp_path / "101.png").is_file()


def test_blank_invalid_and_create(tmp_path, caplog):
    quick_save(gallery(), "  ", 0)
    assert "no workspace folder" in caplog.text
    folder = tmp_path / "nested" / "workspace"
    quick_save(gallery(), str(folder), -1)
    assert not folder.exists()
    prepare_workspace(str(folder))
    quick_save(gallery(), str(folder), 0)
    assert (folder / "1.png").is_file()


def test_workspace_folder_is_saved_in_webui_settings(tmp_path, monkeypatch):
    saved = {}

    class FakeOptions:
        def set(self, key, value):
            saved[key] = value
            return True

        def save(self, filename):
            saved["filename"] = filename

    fake_shared = SimpleNamespace(opts=FakeOptions(), config_filename="ui-config.json")
    monkeypatch.setattr("modules.shared", fake_shared, raising=False)

    folder = tmp_path / "persistent workspace"
    save_workspace_folder(f"  {folder}  ")

    assert saved == {"workspace_folder": str(folder), "filename": "ui-config.json"}
    assert folder.is_dir()


def test_concurrent_saves_never_overwrite(tmp_path):
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: quick_save(gallery(), str(tmp_path), 0), range(20)))
    assert {p.name for p in tmp_path.iterdir()} == {f"{i}.png" for i in range(1, 21)}
    for path in tmp_path.iterdir():
        with Image.open(path) as image:
            image.verify()


def test_gradio_gallery_preprocessing(tmp_path):
    gr = pytest.importorskip("gradio")
    component = gr.Gallery(type="pil")
    data = component.postprocess([item[0] for item in gallery()])
    images = component.preprocess(data)
    quick_save(images, str(tmp_path), 1)
    with Image.open(tmp_path / "1.png") as saved:
        assert saved.getpixel((0, 0)) == images[1][0].getpixel((0, 0))


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_preview_javascript():
    script = Path(__file__).with_name("workspace_preview_test.cjs")
    subprocess.run(["node", str(script)], check=True)


def test_collision_retries_without_overwriting(tmp_path, monkeypatch):
    original = Path.open
    raced = False

    def open_with_collision(path, mode="r", *args, **kwargs):
        nonlocal raced
        if mode == "xb" and not raced:
            raced = True
            path.write_bytes(b"another writer")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_collision)
    quick_save(gallery(), str(tmp_path), 0)
    assert (tmp_path / "1.png").read_bytes() == b"another writer"
    assert (tmp_path / "2.png").is_file()
