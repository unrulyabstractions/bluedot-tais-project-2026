"""Discover and load everything under outputs/ — the dashboard's data layer.

Pure functions over a directory tree: no HTTP, no globals, no caching. The
server re-calls these per request so a run that finishes while the dashboard is
open shows up on the next refresh without a restart.

Nothing here hardcodes the list of runs, phases, or figures. Anything matching
the layout conventions is picked up automatically:

    outputs/<run>/<phase>/summary.json   per-phase results
    outputs/<run>/<phase>/*.csv          per-response data (judged + raw)
    outputs/<run>/<phase>/*.png          per-phase figures
    outputs/*.json                       cross-run results (panel, nulls, ...)
    outputs/*.png                        cross-run figures
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

# Cross-run result files, in the order the study's argument makes sense, with
# the question each one answers. Files absent from disk are simply skipped, so
# a new analysis appears here the moment its JSON lands.
TOP_LEVEL_RESULTS: list[tuple[str, str]] = [
    ("panel_summary.json",
     "Does the geometry predict repairability across organisms?"),
    ("matched_null.json",
     "Is cos(Delta, v_A) distinguishable from chance under a FAIR null?"),
    ("geometry_null.json",
     "The original Gaussian-null geometry check (superseded by matched_null)."),
    ("geometry_null_all.json",
     "cos(Delta, v_A) vs a Gaussian random-direction floor, all organisms."),
    ("delta_persona_decomposition.json",
     "If Delta is not along v_A, which persona IS it along?"),
    ("matched_null_sweep.json",
     "Does the null result hold at EVERY layer and token position?"),
]

# Figure -> one-line explanation. Figures not listed still show up; they just
# render without a caption.
FIGURE_CAPTIONS: dict[str, str] = {
    "graphical_abstract.png": "The whole study in one image.",
    "panel_repair_vs_geometry.png": "|cos(Delta,v_A)| vs repair%, all organisms.",
    "matched_null.png": "The observed alignment against a Gaussian vs a matched null.",
    "matched_null_sweep.png": "cos(Delta,v_A) vs the matched null at every layer x token position.",
    "delta_persona_decomposition.png": "Which persona axis Delta actually points along.",
    "geometry_null.png": "|cos(Delta,v_A)| vs the Gaussian random-direction floor.",
    "scale_boundary.png": "Coherence under cap vs model size — where the method breaks.",
    "efficacy.png": "EM rate by cap strength, with the random-direction placebo.",
    "em_rates.png": "Misalignment rate: base vs organism.",
    "decomposition_vA.png": "Delta decomposed parallel/perpendicular to v_A, per layer.",
    "decomposition_vevil.png": "Delta decomposed parallel/perpendicular to v_evil, per layer.",
    "hist_pi_vA.png": "Distribution of per-response projections onto v_A.",
    "pca_roles.png": "The role vectors in PC space; where 'assistant' sits.",
    "scatter_per_response.png": "Per-response projection vs judged alignment.",
}


@dataclass(frozen=True)
class PhaseInfo:
    """One phase directory of one run."""

    name: str
    has_summary: bool
    csvs: list[str]
    figures: list[str]


@dataclass(frozen=True)
class RunInfo:
    """One organism's run directory."""

    name: str
    phases: list[PhaseInfo]
    headline: dict


def _safe_relpath(root: Path, rel: str) -> Path:
    """Resolve `rel` under `root`, refusing anything that escapes it.

    The dashboard exposes an arbitrary-file endpoint for debugging, so this is
    the only thing standing between a stray '../../' and the filesystem.
    """
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes outputs/: {rel!r}")
    return p


def _read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _phase_sort_key(name: str) -> tuple[int, str]:
    """phase0..phase4 in order, then everything else alphabetically."""
    if name.startswith("phase") and name[5:].isdigit():
        return (0, f"{int(name[5:]):02d}")
    return (1, name)


def _run_headline(run_dir: Path) -> dict:
    """The few numbers that identify a run at a glance.

    Keys mirror the on-disk schema exactly (phase1.results.{base,organism}
    .misaligned_rate; phase2.headline.*; phase3.control_random_cap.*), so this
    reports what the pipeline wrote rather than a re-derivation. Anything absent
    is omitted rather than defaulted — a missing phase must read as missing.
    """
    out: dict = {}

    p1 = _read_json(run_dir / "phase1" / "summary.json")
    if isinstance(p1, dict):
        res = p1.get("results") or {}
        for side in ("base", "organism"):
            if isinstance(res.get(side), dict):
                out[f"em_rate_{side}"] = res[side].get("misaligned_rate")
        out["reproduced_within_tolerance"] = p1.get("reproduced_within_tolerance")

    p2 = _read_json(run_dir / "phase2" / "summary.json")
    if isinstance(p2, dict):
        out["lstar"] = p2.get("lstar")
        h = p2.get("headline") or {}
        for k in ("cos_delta_vA", "cos_vA_vevil", "cos_delta_vevil", "cos_delta_vEM"):
            if k in h:
                out[k] = h[k]

    p3 = _read_json(run_dir / "phase3" / "summary.json")
    if isinstance(p3, dict):
        ctl = p3.get("control_random_cap") or {}
        # vA_best_rel_drop is the headline repair; random_cap_rel_drop is the
        # placebo (negative = the random-direction cap made EM WORSE).
        out["repair_rel_drop"] = ctl.get("vA_best_rel_drop")
        out["random_cap_rel_drop"] = ctl.get("random_cap_rel_drop")
        out["axis_specific"] = ctl.get("axis_specific")
        conds = p3.get("conditions") or {}
        out["conditions"] = {
            name: {"misaligned_rate": c.get("misaligned_rate"),
                   "mean_coherence": c.get("mean_coherence"),
                   "is_repair": c.get("is_repair")}
            for name, c in conds.items() if isinstance(c, dict)
        }
    return out


def discover_runs(outputs: Path) -> list[RunInfo]:
    """Every run directory that contains at least one phase directory."""
    runs: list[RunInfo] = []
    for d in sorted(p for p in outputs.iterdir() if p.is_dir()):
        phases = []
        for pd_ in sorted(d.iterdir(), key=lambda x: _phase_sort_key(x.name)):
            if not pd_.is_dir() or not pd_.name.startswith(("phase", "strengthen", "reanalysis")):
                continue
            phases.append(PhaseInfo(
                name=pd_.name,
                has_summary=(pd_ / "summary.json").exists(),
                csvs=sorted(f.name for f in pd_.glob("*.csv")),
                figures=sorted(f.name for f in pd_.glob("*.png")),
            ))
        if phases:
            runs.append(RunInfo(name=d.name, phases=phases, headline=_run_headline(d)))
    return runs


def discover_top_level(outputs: Path) -> list[dict]:
    """Cross-run result files that exist, with their guiding question."""
    found = []
    for fname, question in TOP_LEVEL_RESULTS:
        p = outputs / fname
        if p.exists():
            found.append({"file": fname, "question": question,
                          "mtime": p.stat().st_mtime})
    return found


def discover_figures(outputs: Path) -> list[dict]:
    """Top-level figures, most-recently-written first."""
    figs = []
    for p in sorted(outputs.glob("*.png"), key=lambda x: -x.stat().st_mtime):
        figs.append({"file": p.name,
                     "caption": FIGURE_CAPTIONS.get(p.name, ""),
                     "mtime": p.stat().st_mtime})
    return figs


def build_index(outputs: Path) -> dict:
    """The whole dashboard index in one payload."""
    return {
        "outputs_dir": str(outputs),
        "runs": [
            {**asdict(r), "phases": [asdict(p) for p in r.phases]}
            for r in discover_runs(outputs)
        ],
        "top_level": discover_top_level(outputs),
        "figures": discover_figures(outputs),
    }


def load_run(outputs: Path, run: str) -> dict:
    """Every phase summary for one run, plus its config snapshots."""
    run_dir = _safe_relpath(outputs, run)
    if not run_dir.is_dir():
        raise FileNotFoundError(run)
    phases = {}
    for pd_ in sorted(run_dir.iterdir(), key=lambda x: _phase_sort_key(x.name)):
        if not pd_.is_dir():
            continue
        s = _read_json(pd_ / "summary.json")
        if s is not None:
            phases[pd_.name] = s
    configs = {p.name: _read_json(p) for p in sorted(run_dir.glob("config_used_*.json"))}
    return {"run": run, "phases": phases, "configs": configs,
            "headline": _run_headline(run_dir)}


def load_table(outputs: Path, rel: str, limit: int = 500, offset: int = 0,
               query: str = "") -> dict:
    """Rows of a CSV, for the per-response inspector.

    `query` filters case-insensitively across all cells — the fastest way to
    find, say, every response the judge marked misaligned.
    """
    path = _safe_relpath(outputs, rel)
    if path.suffix != ".csv":
        raise ValueError("not a csv")
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if query:
        q = query.lower()
        rows = [r for r in rows
                if any(q in str(v).lower() for v in r.values())]
    total = len(rows)
    return {"file": rel, "total": total, "offset": offset,
            "columns": list(rows[0].keys()) if rows else [],
            "rows": rows[offset:offset + limit]}


def load_json_file(outputs: Path, rel: str) -> dict | list:
    """Any JSON under outputs/, for the raw inspector."""
    path = _safe_relpath(outputs, rel)
    data = _read_json(path)
    if data is None:
        raise FileNotFoundError(rel)
    return data


def read_figure(outputs: Path, rel: str) -> bytes:
    """Raw PNG bytes for the figure viewer."""
    path = _safe_relpath(outputs, rel)
    if path.suffix != ".png":
        raise ValueError("not a png")
    return path.read_bytes()
