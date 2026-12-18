"""Make the project root importable when pytest is invoked from any directory."""

from __future__ import annotations

import sys
from pathlib import Path

# The repository is a plain package layout (src/ is importable as `src`), so
# adding the project root to sys.path is enough for `import src.<module>`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
