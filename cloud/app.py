"""Community Cloud entry point for the shared RupeeVision dashboard."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = str(ROOT / "src")
if source not in sys.path:
    sys.path.insert(0, source)
runpy.run_path(str(ROOT / "streamlit_app.py"), init_globals={"CLOUD_MODE": True}, run_name="__main__")
