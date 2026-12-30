"""The packages must import cleanly as the first import of a fresh process.

Importing mjlab loads our tasks as a plugin, so a package that imports mjlab before
the tasks are loaded gets re-entered half-built and mjlab only prints a warning.
"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "statement",
    [
        "from mjlab_microduck.mdp.rewards import posture",
        "from mjlab_microduck.tasks.spin import rewards",
        "from mjlab_microduck.framework import patches",
        "from mjlab_microduck.tasks.velocity import task",
    ],
)
def test_first_import_is_clean(statement):
    result = subprocess.run([sys.executable, "-c", statement], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "[WARN] Failed to load" not in result.stdout + result.stderr
