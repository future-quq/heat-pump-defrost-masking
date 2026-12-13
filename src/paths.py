"""Cache policy shared by direct scripts, subprocesses and tests."""
import os
from pathlib import Path

base = Path(os.getenv("LOCALAPPDATA") or os.getenv("XDG_CACHE_HOME") or Path.home()/".cache")
# Never select the original research project's non-public cache by default.
CACHE_ROOT = Path(os.getenv("HP_DATA_DIR") or base/"HeatPumpDefrostRelease").expanduser().resolve()
S3_CACHE = Path(os.getenv("HP_S3_CACHE") or CACHE_ROOT/"sprint3").expanduser().resolve()
