"""Command-line scripts for the demo and the benchmark experiments."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow both `python experiments/run_demo.py` and `python -m experiments.run_demo`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
