"""Project-owned adapters for the pinned, attributed Simulusion implementation."""

from functools import lru_cache
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_SHA = "4637ad570797ac39bd4c539af3782eb2c3fad8e5"


@lru_cache(maxsize=1)
def use_upstream() -> None:
    checkout = ROOT / "sources/simulusion"
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if sha != UPSTREAM_SHA or dirty:
        raise RuntimeError("Expected the pinned, unmodified Simulusion checkout")
    sys.path.insert(0, str(checkout))
