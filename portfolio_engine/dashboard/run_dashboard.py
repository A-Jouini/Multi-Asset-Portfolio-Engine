"""Launcher wrapper for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> int:
    """Run the Streamlit dashboard app with package-local path resolution."""

    app_path = Path(__file__).with_name("app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    result = subprocess.run(cmd, check=False)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
