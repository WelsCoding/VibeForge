"""Tests for the "x/y" counter of the full size preview.

Run with::

    python tests/run_tests.py -k preview_counter
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_preview_counter_javascript():
    subprocess.run(["node", str(Path(__file__).with_name("preview_counter_test.cjs"))], check=True, cwd=ROOT)
