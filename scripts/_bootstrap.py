"""Make project launchers independent of the working directory."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for source in (PROJECT_ROOT / "lerobot" / "src", PROJECT_ROOT / "src"):
    sys.path.insert(0, str(source))
