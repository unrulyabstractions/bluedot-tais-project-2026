"""Small helpers for saving/loading experiment artifacts consistently."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_rev() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def save_json(obj, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, torch.Tensor):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)

    def clean(o):
        """NaN/inf -> null so the output is strict JSON (bare NaN breaks
        non-Python parsers)."""
        import math

        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    # Two passes on purpose: the first dumps converts tensors/numpy scalars
    # to plain lists/floats (via `default`); re-parsing and walking the
    # result lets `clean` catch NaN/inf anywhere — including values that
    # were inside tensors, which a pre-dump walk of `obj` would miss.
    text = json.dumps(obj, indent=2, default=default)
    path.write_text(json.dumps(clean(json.loads(text)), indent=2))
    return path


def save_tensors(d: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, path)
    return path


def stamp(extra: dict | None = None) -> dict:
    s = {"timestamp_utc": now_iso(), "git_rev": git_rev()}
    if extra:
        s.update(extra)
    return s
