#!/usr/bin/env python
"""Launch the results dashboard.

    uv run scripts/serve.py                  # http://127.0.0.1:8000
    uv run scripts/serve.py --port 8123
    uv run scripts/serve.py --outputs outputs --no-open

Shows every result under outputs/ — the claim ledger (including retracted
claims), the panel, an interactive geometry explorer, per-run phase summaries,
all figures, and a raw artifact inspector for debugging. Results are re-read per
request, so new runs appear on Refresh without restarting.
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.dashboard import serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs", help="results directory to serve")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-open", action="store_true", help="don't open a browser")
    args = ap.parse_args()

    outputs = Path(args.outputs)
    if not outputs.is_absolute():
        outputs = ROOT / outputs
    if not outputs.is_dir():
        raise SystemExit(f"no such outputs directory: {outputs}")

    if not args.no_open:
        url = f"http://{args.host}:{args.port}"
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()

    serve(outputs.resolve(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
