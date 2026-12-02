"""Build the environment used by Vizi to launch this plugin."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    subprocess.run(
        ["uv", "sync", "--locked", "--extra", "vizi", "--python", sys.executable],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
