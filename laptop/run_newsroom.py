"""Launcher for ``python3 -I run_newsroom.py``.

``-I`` ignores PYTHONPATH and does not put this folder on ``sys.path``, so add it here.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from newsroom.cli import main  # noqa: E402

raise SystemExit(main())
