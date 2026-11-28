"""Test entry point.

Running ``pytest`` directly makes the WebUI's argument parser choke on pytest's
own CLI arguments, so ``tests/conftest_free_runner.py`` style isolation is not
needed: instead this runner sets ``IGNORE_CMD_ARGS_ERRORS`` (which makes the
WebUI use ``parse_known_args``) before pytest is imported.

Usage::

    python tests/run_tests.py [-k EXPRESSION]
"""

import os
import sys

os.environ.setdefault("IGNORE_CMD_ARGS_ERRORS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "modules_forge", "packages"))


def main() -> int:
    import pytest

    argv = [os.path.join(ROOT, "tests"), "-q", *sys.argv[1:]]
    return pytest.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
