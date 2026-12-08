"""Interactive audit explorer: a Dash + Mantine UI over ``src/fta`` and ``results/``.

Run from the repository root::

    python -m app

Every number on screen is read from ``results/*.json`` / ``results/*.csv``
(written by ``scripts/run_audit.py``) or computed live by ``fta.explorer``,
which reproduces the audit's primary model. The UI transcribes nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Until the package is installed (``pip install -e .``) make ``fta`` importable
# the same way the scripts do.
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
