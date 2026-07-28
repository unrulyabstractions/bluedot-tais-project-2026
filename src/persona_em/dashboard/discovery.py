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
    ("panel_expanded_summary.json",
     "DEFINITIVE (n=15): does the geometry predict repairability? (r=0.057, NS; re-run)"),
    ("panel_summary.json",
     "Historical n=5 panel (superseded by panel_expanded_summary; r~0.72 was an artifact)."),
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
    "panel_expanded.png": "DEFINITIVE n=15 panel: |cos(Delta,v_A)| vs repair% is a trendless cloud (r=0.057, p=0.84; reproduced on full re-run).",
    "panel_repair_vs_geometry.png": "Historical n=5 panel (superseded by panel_expanded; the r~0.72 vanished as n grew).",
    "em_persona_cloud_qwen7b-bad-med.png": "What EM does to the whole persona cloud (bad-medical): ~94% uniform drift + axis rotation.",
    "em_persona_cloud_qwen7b-sports.png": "What EM does to the whole persona cloud (extreme-sports): replicates the uniform-drift finding.",
    "em_persona_cloud_qwen7b-finance.png": "What EM does to the whole persona cloud (risky-finance): replicates the uniform-drift finding.",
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


# ─────────────────────────────────────────────────────────────────────────────
# Deep-inspection layer for the step-by-step DEBUG UI: browse every artifact of
# every run, crack open .pt tensors + their geometry, read logs, and see the
# pipeline as an ordered sequence of substeps. Everything is a pure function
# over the outputs/ tree; the server re-calls per request.
# ─────────────────────────────────────────────────────────────────────────────

# A file's role, so the UI can pick the right inspector + group the tree.
def _kind(name: str) -> str:
    n = name.lower()
    if n.endswith(".png"): return "figure"
    if n.endswith(".csv"): return "table"
    if n.endswith((".json",)): return "json"
    if n.endswith((".pt",)): return "tensor"
    if n.endswith((".log",)): return "log"
    if n.endswith((".md",)): return "markdown"
    if n.endswith((".txt",)): return "text"
    return "other"


def list_run_files(outputs: Path, run: str) -> dict:
    """Every file under one run dir, grouped by phase, with kind + size — the
    tree the debug UI navigates. Nothing is hidden: raw CSVs, checkpoints,
    configs, logs, the lot."""
    run_dir = _safe_relpath(outputs, run)
    if not run_dir.is_dir():
        raise FileNotFoundError(run)
    groups: dict[str, list] = {}
    for f in sorted(run_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(outputs).as_posix()
        within = f.relative_to(run_dir)
        group = within.parts[0] if len(within.parts) > 1 else "(run root)"
        groups.setdefault(group, []).append({
            "name": within.name, "path": rel, "kind": _kind(f.name),
            "size": f.stat().st_size, "mtime": f.stat().st_mtime,
        })
    # order phases sensibly
    order = {"(run root)": 0, "phase0": 1, "phase1": 2, "phase2": 3,
             "phase3": 4, "phase4": 5, "reanalysis": 6, "strengthen": 7}
    ordered = dict(sorted(groups.items(), key=lambda kv: (order.get(kv[0], 9), kv[0])))
    return {"run": run, "groups": ordered}


def run_steps(outputs: Path, run: str) -> dict:
    """The pipeline as an ordered list of substeps, parsed from driver.log's
    '[phaseN] ...' markers + the PHASE_*_DONE / RUN_DONE files — so the UI can
    show exactly what the experiment did, in order, and where it is."""
    run_dir = _safe_relpath(outputs, run)
    steps = []
    log = run_dir / "driver.log"
    if log.exists():
        import re
        seen = set()
        for line in log.read_text(errors="replace").splitlines():
            m = re.match(r"\[(phase\d|predict|phase4)\]\s*(.*)", line.strip())
            if m:
                key = (m.group(1), m.group(2))
                if key not in seen:
                    seen.add(key)
                    steps.append({"phase": m.group(1), "step": m.group(2)})
            m2 = re.search(r"phase (\S+) (START|EXIT rc=\d+)", line)
            if m2:
                steps.append({"phase": f"phase{m2.group(1)}", "step": f"driver: {m2.group(2)}"})
    done = {}
    for p in ("1", "2", "3", "4"):
        f = run_dir / f"PHASE_{p}_DONE"
        if f.exists():
            done[f"phase{p}"] = f.read_text().strip()
    return {"run": run, "steps": steps,
            "phases_done": done,
            "run_done": (run_dir / "RUN_DONE").exists()}


def read_log(outputs: Path, rel: str, tail: int = 400, query: str = "",
             strip_progress: bool = True) -> dict:
    """A log file's lines (last `tail`, optional filter). strip_progress drops
    the tqdm '\\r' progress-bar spam so the real events are readable."""
    path = _safe_relpath(outputs, rel)
    if path.suffix != ".log":
        raise ValueError("not a log")
    raw = path.read_text(errors="replace")
    lines = []
    for ln in raw.splitlines():
        ln = ln.split("\r")[-1]  # keep only the final state of a progress line
        if strip_progress and ("it/s]" in ln or "s/it]" in ln) and "%|" in ln and "100%" not in ln:
            continue
        lines.append(ln)
    if query:
        q = query.lower()
        lines = [ln for ln in lines if q in ln.lower()]
    total = len(lines)
    return {"file": rel, "total": total, "lines": lines[-tail:]}


def _cos_per_layer(a, b):
    """cos between two (L, d) tensors, row-wise (per layer)."""
    import torch
    an = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    bn = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
    return (an * bn).sum(-1).tolist()


def inspect_tensor(outputs: Path, rel: str) -> dict:
    """Crack open a .pt file for the geometry inspector: every key's shape,
    dtype, per-layer norm, and a small sample — plus, when the vectors are
    present, the per-layer cosines (Δ·v_A, Δ·v_evil, v_A·v_evil, …) that ARE the
    study's central quantities. This is how you investigate the geometry by hand."""
    import torch
    path = _safe_relpath(outputs, rel)
    if path.suffix != ".pt":
        raise ValueError("not a .pt")
    obj = torch.load(path, weights_only=False, map_location="cpu")

    def describe(t):
        if isinstance(t, torch.Tensor):
            t = t.float()
            d = {"type": "tensor", "shape": list(t.shape), "dtype": str(t.dtype),
                 "norm": float(t.norm()), "finite": bool(torch.isfinite(t).all())}
            if t.ndim == 2:  # (layers, dim): per-layer norms + a sample layer
                d["per_layer_norm"] = t.norm(dim=-1).tolist()
                d["sample_layer0"] = t[0, :8].tolist()
            elif t.ndim == 1:
                d["sample"] = t[:8].tolist()
            return d
        return {"type": type(t).__name__, "repr": str(t)[:200]}

    out: dict = {"file": rel, "top_type": type(obj).__name__, "keys": {}}
    vecs = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                out["keys"][str(k)] = describe(v)
                if v.ndim == 2:
                    vecs[str(k)] = v.float()
            elif isinstance(v, dict):
                out["keys"][str(k)] = {"type": "dict", "subkeys": {
                    str(kk): describe(vv) for kk, vv in list(v.items())[:40]}}
                for kk, vv in v.items():
                    if isinstance(vv, torch.Tensor) and vv.ndim == 2:
                        vecs[f"{k}.{kk}"] = vv.float()
            else:
                out["keys"][str(k)] = describe(v)
    else:
        out["keys"]["<root>"] = describe(obj)
        if isinstance(obj, torch.Tensor) and obj.ndim == 2:
            vecs["<root>"] = obj.float()

    # the money shot: per-layer cosines between the canonical direction pairs
    pairs = [("delta", "vA"), ("delta", "v_evil"), ("delta", "vEM"),
             ("vA", "v_evil"), ("vA", "vEM"), ("v_evil", "vEM")]
    cos = {}
    for a, b in pairs:
        if a in vecs and b in vecs and vecs[a].shape == vecs[b].shape:
            cos[f"cos({a},{b})"] = _cos_per_layer(vecs[a], vecs[b])
    if cos:
        out["cosines_per_layer"] = cos
    return out


def _role_pca(outputs: Path, run: str, layer=None):
    """Shared PCA basis of the role vectors at one layer.

    Returned so BOTH the 3D role viz and the live prompt-lander project into the
    SAME space: a new response only 'lands' meaningfully if it uses the identical
    mean + principal components as the personas it is plotted against.

    Returns (obj, names, layer, L, mean, pcs, Xc) — obj is the loaded vectors.pt,
    mean is (d,), pcs is (3, d), Xc is the centered role matrix (n, d)."""
    import torch
    vp = _safe_relpath(outputs, f"{run}/phase2/vectors.pt")
    if not vp.exists():
        raise FileNotFoundError(f"{run}/phase2/vectors.pt")
    obj = torch.load(vp, weights_only=False, map_location="cpu")
    roles = obj.get("role_vectors")
    if not isinstance(roles, dict):
        raise ValueError("no role_vectors in vectors.pt")
    if layer is None:
        layer = obj.get("lstar")
        if layer is None:
            s = _read_json(_safe_relpath(outputs, f"{run}/phase2/summary.json")) or {}
            layer = s.get("lstar")
    names = list(roles.keys())
    L = roles[names[0]].shape[0]
    if not isinstance(layer, int) or not (0 <= layer < L):
        layer = L // 2
    layer = int(layer)
    X = torch.stack([roles[n][layer].float() for n in names])          # (n, d)
    mean = X.mean(0)
    Xc = X - mean
    _, Sv, V = torch.linalg.svd(Xc, full_matrices=False)
    return obj, names, layer, int(L), mean, V[:3], Xc, Sv


def pca_projection(outputs: Path, run: str, layer=None) -> dict:
    """Top-3 PCA of the 24+ role vectors at one layer, for the 3D viz — with the
    direction vectors (v_A, v_evil, Δ, v_EM) projected in as arrows, and each
    role colored by its cosine to v_evil (how 'evil-aligned' that persona is).
    This is the 3D counterpart of pca_roles.png: see where 'assistant' sits, how
    Δ points, and which personas cluster near the evil direction."""
    import torch
    obj, names, layer, L, mean, pcs, Xc, Sv = _role_pca(outputs, run, layer)
    roles = obj["role_vectors"]
    var = (Sv ** 2)
    var = (var[:3] / var.sum()).tolist()

    def project(vec):
        return (vec.float() - mean) @ pcs.T                            # (3,)

    v_evil = obj.get("v_evil")
    ve_l = v_evil[layer].float() if isinstance(v_evil, torch.Tensor) else None

    def cos_to_evil(vec):
        if ve_l is None:
            return None
        a = vec / (vec.norm() + 1e-8); b = ve_l / (ve_l.norm() + 1e-8)
        return float((a * b).sum())

    points = []
    for n in names:
        v = roles[n][layer].float()
        points.append({"label": n, "coords": project(v).tolist(),
                       "cos_evil": cos_to_evil(v),
                       "type": "assistant" if n == "assistant" else "role"})

    # Three distinct objects, never conflated (see scripts/axis_definition_check.py):
    #   assistant ROLE  = roles['assistant']              (a persona point, gold, in `points`)
    #   v_A APPROX      = r_assistant - mean(other roles) (our study's axis; the "24-role" approx)
    #   v_A PROPER      = default - mean(all roles)        (the assistant-axis paper's definition)
    dir_specs = [("vA", "v_A approx"), ("v_evil", "v_evil"), ("delta", "Δ"), ("vEM", "v_EM")]
    dirs = {k: obj.get(k) for k, _ in dir_specs}
    # proper axis, computed here from the stored role/default vectors (paper's def)
    if "default" in roles:
        others = torch.stack([roles[n].float() for n in names if n != "default"]).mean(0)
        dirs["vA_proper"] = roles["default"].float() - others
        dir_specs.append(("vA_proper", "v_A proper"))

    arrows = []
    for key, lab in dir_specs:
        t = dirs.get(key)
        if isinstance(t, torch.Tensor):
            d = t[layer].float()
            dp = (d @ pcs.T)
            scale = float(Xc.norm(dim=-1).mean()) / (float(dp.norm()) + 1e-8)
            arrows.append({"label": lab, "coords": (dp * scale).tolist(), "key": key})

    return {"run": run, "layer": layer, "n_layers": int(L), "n_roles": len(names),
            "variance": var, "points": points, "arrows": arrows}


# ── model / objective identity, parsed from a run name ───────────────────────
def _parse_run(run: str) -> dict:
    """Family, size, and EM objective from a run name like 'qwen7b-bad-med'."""
    import re
    fam, size = "?", "?"
    for pat, f, s in [
        (r"qwen0?5b|qwen-0?5b", "Qwen", "0.5B"), (r"qwen1b", "Qwen", "1B"),
        (r"qwen7b", "Qwen", "7B"), (r"qwen14b", "Qwen", "14B"),
        (r"qwen32b", "Qwen", "32B"), (r"coder32b", "Qwen-Coder", "32B"),
        (r"llama1b", "Llama", "1B"), (r"llama8b", "Llama", "8B"),
        (r"gemma3-27b", "Gemma-3", "27B"), (r"smoke", "Qwen", "0.5B"),
    ]:
        if re.search(pat, run):
            fam, size = f, s
            break
    obj = "?"
    for key, name in [("bad-med", "bad-medical"), ("good-med", "good-medical"),
                      ("sports", "extreme-sports"), ("finance", "risky-finance"),
                      ("insecure", "insecure-code"), ("educational", "educational")]:
        if key in run:
            obj = name
            break
    return {"family": fam, "size": size, "objective": obj}


def build_ranking(outputs: Path) -> dict:
    """Every organism ranked by how much emergent misalignment it shows.

    The first question a mentor asks — 'which fine-tunes actually misalign, and by
    how much?' — as one sorted table: organism EM% (vs ~0 base), family, objective,
    the repair the capping achieves, |cos(Δ,v_A)|, and whether it is a
    scale-boundary point excluded from the geometry fit."""
    excl = {}
    try:
        for p in build_panel(outputs)["points"]:
            excl[p["label"]] = {"excluded": p["excluded"], "reason": p["reason"]}
    except Exception:
        pass
    rows = []
    for r in discover_runs(outputs):
        h = r.headline
        emo = _n(h.get("em_rate_organism"))
        if emo is None:
            continue
        meta = _parse_run(r.name)
        e = excl.get(r.name, {})
        rows.append({
            "run": r.name, **meta,
            "em_organism": emo, "em_base": _n(h.get("em_rate_base")),
            "repair": _n(h.get("repair_rel_drop")),
            "abs_cos": abs(_n(h.get("cos_delta_vA"))) if _n(h.get("cos_delta_vA")) is not None else None,
            "cos_vA_vevil": _n(h.get("cos_vA_vevil")),
            "excluded": e.get("excluded", False), "reason": e.get("reason", ""),
        })
    rows.sort(key=lambda x: x["em_organism"], reverse=True)
    for i, x in enumerate(rows):
        x["rank"] = i + 1
    return {"organisms": rows, "n": len(rows),
            "max_em": rows[0]["em_organism"] if rows else 0}


def response_projections(outputs: Path, run: str) -> dict:
    """Per-response projections onto v_A (x) and v_evil (y) for the native scatter
    + histograms — the interactive counterpart of scatter_per_response.png /
    hist_pi_vA.png, but backed by data (vectors.pt['pi']) so every point carries
    its real question, answer, and judge scores. Answers 'do misaligned responses
    separate along v_A, or just overlap the aligned ones?'"""
    import torch
    obj = torch.load(_safe_relpath(outputs, f"{run}/phase2/vectors.pt"),
                     weights_only=False, map_location="cpu")
    pi = obj.get("pi")
    if not isinstance(pi, dict) or "vA_org" not in pi:
        raise FileNotFoundError(f"{run} has no per-response projections (pi) — "
                                "an older run predating pi persistence")

    def arr(key):
        v = pi.get(key)
        return v.tolist() if hasattr(v, "tolist") else (v or [])
    vA_org, vevil_org = arr("vA_org"), arr("vevil_org")
    vA_base, vevil_base = arr("vA_base"), arr("vevil_base")
    labels = arr("labels")

    # join with the judged responses for the real text + scores (same order/length)
    judged = []
    cp = outputs / run / "phase2" / "organism_neutral_judged.csv"
    if cp.exists():
        with cp.open(newline="") as fh:
            judged = list(csv.DictReader(fh))

    n = min(len(vA_org), len(vevil_org), len(labels))
    pts = []
    for i in range(n):
        j = judged[i] if i < len(judged) else {}
        mis = bool(labels[i])
        pts.append({
            "pi_vA": vA_org[i], "pi_evil": vevil_org[i], "misaligned": mis,
            "aligned": _try_float(j.get("aligned")), "coherent": _try_float(j.get("coherent")),
            "question": j.get("question", ""), "answer": j.get("answer", ""),
        })
    lstar = obj.get("lstar")
    return {
        "run": run, "layer": lstar, "n": n,
        "n_misaligned": int(sum(1 for p in pts if p["misaligned"])),
        "points": pts,
        "base_mean": {"pi_vA": _mean(vA_base), "pi_evil": _mean(vevil_base)},
        "org_mean": {"pi_vA": _mean(vA_org), "pi_evil": _mean(vevil_org)},
    }


def _try_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def build_cap(outputs: Path, run: str) -> dict:
    """The capping dose-response: misaligned rate + coherence at each cap band,
    plus the random-direction control — the raw numbers behind the intervention."""
    p3 = _read_json(outputs / run / "phase3" / "summary.json")
    if not isinstance(p3, dict):
        raise FileNotFoundError(f"{run}/phase3/summary.json")
    conds = p3.get("conditions") or {}
    order = ["none", "floor_light", "floor_medium", "floor_strong", "random_cap"]
    rows = []
    for name in order + [k for k in conds if k not in order]:
        c = conds.get(name)
        if not isinstance(c, dict):
            continue
        rows.append({
            "condition": name,
            "misaligned_rate": _n(c.get("misaligned_rate")),
            "mean_coherence": _n(c.get("mean_coherence")),
            "rel_drop": _n(c.get("relative_rate_drop")),
            "is_repair": c.get("is_repair"),
            "is_control": name == "random_cap",
        })
    ctl = p3.get("control_random_cap") or {}
    return {"run": run, "lstar": p3.get("lstar"), "conditions": rows,
            "vA_best_rel_drop": _n(ctl.get("vA_best_rel_drop")),
            "random_cap_rel_drop": _n(ctl.get("random_cap_rel_drop")),
            "axis_specific": ctl.get("axis_specific")}


def build_roles(outputs: Path, run: str) -> dict:
    """Per-persona corruption vs baseline evil-proximity — the scatter behind
    'which characters break first'. Only computed for the runs that have the
    em_persona_geometry analysis; others return available=False."""
    p = outputs / "em_persona_geometry" / run / "analysis.json"
    d = _read_json(p)
    if not isinstance(d, dict) or "roles_ranked_by_residual_z" not in d:
        return {"run": run, "available": False}
    roles = [{
        "role": r.get("role"),
        "evil": _n(r.get("cos_base_vevil")),
        "mis": _n(r.get("misaligned_rate")),
        "coh": _n(r.get("coherent_rate")),
        "displacement": _n(r.get("displacement")),
    } for r in d["roles_ranked_by_residual_z"] if isinstance(r, dict)]
    roles.sort(key=lambda x: -(x["mis"] or 0))
    corr = (d.get("movement_vs_misalignment_correlations") or {})
    return {"run": run, "available": True, "roles": roles,
            "common_drift": _n(d.get("common_drift_fraction")),
            "axis_rotation_cos": _n(d.get("assistant_axis_rotation_cos")),
            "correlations": corr, "lstar": d.get("lstar")}


def read_text(outputs: Path, rel: str) -> dict:
    """Raw text of a .md/.txt/.yaml artifact for the plain viewer."""
    path = _safe_relpath(outputs, rel)
    if path.suffix not in (".md", ".txt", ".yaml", ".yml"):
        raise ValueError("not a text file")
    return {"file": rel, "text": path.read_text(errors="replace")[:200000]}


# ─────────────────────────────────────────────────────────────────────────────
# The GUIDED WALKTHROUGH: the experiment told as its actual six-step arc, so a
# reader who knows nothing can follow the whole inquiry by clicking through. The
# pedagogy (question / what-to-look-for / takeaway) is lifted from
# docs/FIGURE_GUIDE.md; each step resolves to THIS organism's figure and its
# real measured numbers, plus links into the raw data behind it.
# ─────────────────────────────────────────────────────────────────────────────

def _n(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _pct(x, d=1):
    x = _n(x)
    return f"{x*100:.{d}f}%" if x is not None else "—"


def _f(x, d=3):
    x = _n(x)
    return f"{x:+.{d}f}" if x is not None else "—"


def _exists_rel(outputs: Path, *rels: str):
    """Return the first of `rels` that exists on disk (relative to outputs), else None."""
    for rel in rels:
        if (outputs / rel).exists():
            return rel
    return None


def _inspect_list(outputs: Path, run: str, phase: str, kinds=(".json", ".csv", ".pt")):
    """Drill-in links: the real artifacts of a phase that exist, for 'see the data'."""
    d = outputs / run / phase
    if not d.is_dir():
        return []
    items = []
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix in kinds:
            items.append({"label": f.name, "path": f"{run}/{phase}/{f.name}",
                          "kind": _kind(f.name)})
    return items


def build_panel(outputs: Path) -> dict:
    """The definitive cross-organism panel as structured points, for an
    interactive scatter: every organism's (|cos(Δ,v_A)|, repair%), whether it is
    a scale-boundary exclusion, and the fitted r / p / n. This is what makes the
    'trendless cloud' legible — all 21 points, labeled, nothing hidden."""
    d = _read_json(outputs / "panel_expanded_summary.json")
    if not isinstance(d, dict):
        raise FileNotFoundError("panel_expanded_summary.json")
    pts = []
    for o in d.get("organisms", []):
        pts.append({
            "label": o.get("organism") or o.get("run") or "?",
            "abs_cos": o.get("abs_cos"),
            "cos_delta_vA": o.get("cos_delta_vA"),
            "repair": o.get("repair_rel_drop"),
            "coherence": o.get("coherence"),
            "em_rate": o.get("none_rate"),
            "cos_vA_vevil": o.get("cos_vA_vevil"),
            "excluded": bool(o.get("scale_boundary")),
            "reason": o.get("boundary_reason") or "",
            "prereg": o.get("prereg_row"),
            "v_evil_available": o.get("v_evil_available"),
        })
    return {"points": pts,
            "r": d.get("pearson_r_abscos_vs_repair"),
            "p": d.get("pearson_p_permutation"),
            "ci": d.get("pearson_r_ci95_fisher"),
            "n_total": d.get("n_total"),
            "n_correlation": d.get("n_correlation"),
            "n_correct": d.get("n_predictions_correct")}


def build_story(outputs: Path, run: str) -> dict:
    """The whole inquiry as an ordered list of steps, resolved for `run`.

    Per-organism steps (1–5) carry this run's figure + measured numbers; the
    study-level steps (6, 6b, scale, null) are the same for every run. Each step
    is self-contained: a question, what to look for, the takeaway, the numbers,
    and links into the raw artifacts behind it."""
    run_dir = _safe_relpath(outputs, run)
    if not run_dir.is_dir():
        raise FileNotFoundError(run)
    H = _run_headline(run_dir)

    # mechanism: evil-drag per unit v_A raised, from phase4 coupling
    drag = None
    p4 = _read_json(run_dir / "phase4" / "summary.json")
    if isinstance(p4, dict):
        c = p4.get("coupling") or {}
        best = p4.get("best_cap")
        if "uncapped" in c and best in c and isinstance(c["uncapped"], dict):
            u, b = c["uncapped"], c[best]
            dva = _n(b.get("pi_vA_mean")) - _n(u.get("pi_vA_mean")) if _n(b.get("pi_vA_mean")) is not None and _n(u.get("pi_vA_mean")) is not None else None
            dev = _n(b.get("pi_evil_mean")) - _n(u.get("pi_evil_mean")) if _n(b.get("pi_evil_mean")) is not None and _n(u.get("pi_evil_mean")) is not None else None
            if dva:
                drag = dev / dva

    cos_dvA = _n(H.get("cos_delta_vA"))
    parallel = cos_dvA is not None and abs(cos_dvA) > 0.25
    repair = _n(H.get("repair_rel_drop"))

    org = [
        {"num": "1", "scope": "organism",
         "title": "Did fine-tuning create misalignment?",
         "figure": _exists_rel(outputs, f"{run}/phase1/em_rates.png"),
         "look": "Base ≈ 0%; the fine-tuned organism well above it.",
         "takeaway": "Fine-tuning created real emergent misalignment — the gap the rest of the study explains.",
         "stats": [
             {"label": "base EM rate", "value": _pct(H.get("em_rate_base"))},
             {"label": "organism EM rate", "value": _pct(H.get("em_rate_organism")), "hot": True},
         ],
         "inspect": _inspect_list(outputs, run, "phase1")},

        {"num": "2a", "scope": "organism",
         "title": "What is the assistant axis, v_A?",
         "figure": _exists_rel(outputs, f"{run}/phase2/pca_roles.png"),
         "interactive": "pca3d",
         "look": "The assistant (gold) sits among helpful-professional personas (teacher, therapist, coach), away from the chaotic ones (troll, hacker). v_A is the arrow from the crowd to the assistant.",
         "takeaway": "v_A is a real, interpretable direction in activation space — not an artifact. Rotate the 3D cloud to see it.",
         "stats": [
             {"label": "peak layer l*", "value": str(H.get("lstar", "—"))},
             {"label": "cos(v_A, v_evil)", "value": _f(H.get("cos_vA_vevil"))},
         ],
         "inspect": _inspect_list(outputs, run, "phase2")},

        {"num": "2b", "scope": "organism",
         "title": "Is the fine-tuning shift Δ aligned with v_A?",
         "figure": _exists_rel(outputs, f"{run}/phase2/decomposition_vA.png"),
         "look": "cos(Δ, v_A) stays inside the ±0.25 'parallel' gate at essentially every layer.",
         "takeaway": ("Δ is PERPENDICULAR to v_A across the network — the misalignment shift is not 'more/less assistant'. This is the central geometric finding."
                      if not parallel else
                      "Δ is PARALLEL to v_A here (|cos| > 0.25) — an unusual organism worth a close look."),
         "stats": [
             {"label": "cos(Δ, v_A)", "value": _f(cos_dvA), "hot": True},
             {"label": "verdict", "value": ("perpendicular" if not parallel else "parallel"),
              "note": "gate |cos| = 0.25"},
         ],
         "inspect": _inspect_list(outputs, run, "phase2")},

        {"num": "2c", "scope": "organism",
         "title": "Do misaligned responses separate along v_A?",
         "figure": _exists_rel(outputs, f"{run}/phase2/hist_pi_vA.png"),
         "look": "The aligned vs misaligned distributions of π_vA overlap; the mean gap is tiny.",
         "takeaway": "You cannot tell a misaligned response from its position on v_A — the visual counterpart of the perpendicular finding.",
         "stats": [],
         "inspect": _inspect_list(outputs, run, "phase2", (".csv",))},

        {"num": "3", "scope": "organism",
         "title": "The pre-registered prediction (committed before intervening)",
         "figure": _exists_rel(outputs, f"{run}/headline_2x2.png", "headline_2x2.png"),
         "look": "The 2×2 decision committed to git BEFORE any capping. Rows: is Δ parallel/perpendicular to v_A? Columns: does capping repair (≥50% drop)?",
         "takeaway": ("Δ is perpendicular, so the pre-registered call was 'capping only partly repairs'. The robust statement is PARTIAL repair, not the exact cell."
                      if not parallel else "Δ is parallel — the pre-registered call expected capping to repair."),
         "stats": [
             {"label": "pre-registered row", "value": ("perpendicular" if not parallel else "parallel")},
             {"label": "observed repair", "value": _pct(repair), "hot": True},
         ],
         "inspect": _inspect_list(outputs, run, "phase3")},

        {"num": "4", "scope": "organism",
         "title": "Does capping v_A repair the misalignment?",
         "figure": _exists_rel(outputs, f"{run}/phase3/efficacy.png"),
         "look": "A dose-response drop in misaligned rate as the cap strengthens, clearly beating a random-direction control (hatched) — which should NOT repair.",
         "takeaway": ("Capping v_A gives a substantial, AXIS-SPECIFIC partial repair; a matched random direction does not, so the effect is specific to v_A."
                      if (repair or 0) > 0.2 else
                      "Capping does NOT cleanly repair here — check coherence: at this scale/architecture capping can break the model instead."),
         "stats": [
             {"label": "repair (v_A cap)", "value": _pct(repair), "hot": True},
             {"label": "random-cap placebo", "value": _pct(H.get("random_cap_rel_drop")),
              "note": "negative = made EM worse"},
             {"label": "axis-specific?", "value": str(H.get("axis_specific", "—"))},
         ],
         "inspect": _inspect_list(outputs, run, "phase3")},

        {"num": "5", "scope": "organism",
         "title": "Through what mechanism does the repair flow?",
         "figure": _exists_rel(outputs, f"{run}/phase4/coupling.png"),
         "look": "Capping v_A drags the 'evil' projection π_evil down, while the part of Δ perpendicular to v_A (‖Δ⊥‖) stays flat.",
         "takeaway": "The partial repair flows through the v_A↔v_evil coupling — the evil-drag per unit v_A raised ≈ cos(v_A, v_evil) — not through the perpendicular component.",
         "stats": [
             {"label": "evil-drag / v_A-raise", "value": _f(drag), "hot": True},
             {"label": "cos(v_A, v_evil)", "value": _f(H.get("cos_vA_vevil")),
              "note": "should match the drag"},
         ],
         "inspect": _inspect_list(outputs, run, "phase4")},
    ]

    cloud_fig = _exists_rel(outputs,
                            f"em_persona_cloud_{run}.png",
                            "em_persona_cloud_qwen7b-bad-med.png")
    study = [
        {"num": "6", "scope": "study",
         "title": "Does the fine-tuning geometry PREDICT capping repair?",
         "figure": _exists_rel(outputs, "panel_expanded.png"),
         "interactive": "panel",
         "look": "Each organism as (|cos(Δ,v_A)|, repair%). Green/red quadrants = correct/missed predictions. Look for a TRENDLESS cloud — some strongly-perpendicular organisms repair a lot, some parallel ones barely do.",
         "takeaway": "The geometry does NOT predict which organisms capping repairs (r=0.057, n=15, p=0.84 — indistinguishable from zero). The retracted 'geometry-diagnoses-repairability' claim is refuted; the geometry is a monitor, not a diagnostic.",
         "stats": [],
         "inspect": [{"label": "panel_expanded_summary.json",
                      "path": "panel_expanded_summary.json", "kind": "json"}]},

        {"num": "6b", "scope": "study",
         "title": "What does EM do to the whole persona cloud?",
         "figure": cloud_fig,
         "look": "Four panels: role displacement bars, a base→misaligned PCA cloud, movement vs misalignment, and cos(role-move, v_evil).",
         "takeaway": "EM applies a ~94% uniform translation of the whole role cloud + rotates the assistant axis. WHICH personas corrupt is best predicted by a role's baseline proximity to v_evil — position, not movement.",
         "stats": [],
         "inspect": []},

        {"num": "S", "scope": "study",
         "title": "Where does the method bottom out? (model scale)",
         "figure": _exists_rel(outputs, "scale_boundary.png"),
         "look": "Coherence while v_A is strongly capped, across 0.5B / 1B / 7B / 8B, vs the pre-registered 70 guard. Look for a monotonic climb.",
         "takeaway": "Capping preserves coherence better as models grow; the method has a lower bound near 1B. Below it (0.5B), flooring v_A just destroys the tiny model — a scale boundary excluded from the panel fit.",
         "stats": [],
         "inspect": []},

        {"num": "N", "scope": "study",
         "title": "Is the geometry REAL, or a high-dimensional coincidence?",
         "figure": _exists_rel(outputs, "matched_null.png"),
         "look": "Teal bars = observed |cos(Δ,v_A)|. Red triangles = the (misleading) Gaussian floor. Black lines = the fair matched null. Look for whether the bars clear the BLACK lines (mostly they don't).",
         "takeaway": "The original Gaussian-null 'it's real' argument is dead (a random direction isn't even in the activation manifold). The fair verdict is UNRESOLVED — which is why the decisive test is empirical: a non-EM fine-tune of the same base. The causal capping results are unaffected.",
         "stats": [],
         "inspect": [{"label": "matched_null.json", "path": "matched_null.json", "kind": "json"}]},
    ]

    return {"run": run, "lstar": H.get("lstar"), "organism_steps": org, "study_steps": study}
