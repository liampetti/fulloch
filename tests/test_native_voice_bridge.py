"""Exercise the dashboard's native voice button routing in Node when available."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_dashboard_routes_buttons_to_native_voice():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    script = Path(__file__).with_name("native_voice_bridge_probe.mjs")
    subprocess.run(
        [node, str(script)],
        check=True, timeout=10, capture_output=True,
    )
