"""Reproducibility metadata: timestamps, Python and pinned dependency versions."""

from __future__ import annotations

import importlib.metadata
import platform
from datetime import datetime, timezone
from typing import Any

PACKAGES = (
    "numpy",
    "scipy",
    "matplotlib",
    "qiskit",
    "qiskit-aer",
    "pytest",
)


def dependency_versions() -> dict[str, str]:
    """Return installed versions of the packages used by this project."""
    versions: dict[str, str] = {}
    # importlib.metadata reads the ACTUAL installed distributions, so the
    # manifest in results/raw cannot drift from what was really executed.
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


def environment_info() -> dict[str, Any]:
    """Return a JSON-serialisable description of the runtime environment."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": dependency_versions(),
    }
