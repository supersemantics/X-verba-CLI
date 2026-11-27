"""X-VERBA v0.8.0 — Governance Intelligence Platform"""

__version__ = "0.8.0"

from x_verba.engine import (
    ScanEngine,
    OutputFormatter,
    TendencyState,
)

from x_verba.writer import (
    OutputWriter,
)

from x_verba.cli import (
    main,
)

__all__ = [
    "ScanEngine",
    "OutputFormatter",
    "TendencyState",
    "OutputWriter",
    "main",
]
