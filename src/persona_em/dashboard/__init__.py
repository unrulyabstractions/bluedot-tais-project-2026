"""Interactive dashboard over outputs/ — every result, figure and raw artifact.

    uv run scripts/serve.py

`discovery` is the data layer (pure, testable); `server` is the HTTP layer.
Nothing is precomputed: results are re-read per request, so a run that finishes
while the dashboard is open appears on the next refresh.
"""

from .discovery import build_index, discover_runs, load_run
from .server import serve

__all__ = ["build_index", "discover_runs", "load_run", "serve"]
