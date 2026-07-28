"""Live prompt-lander: run an organism on a typed prompt and project its response
into the SAME v_A / v_evil / role-PCA space as the rest of the study.

Faithful to the pipeline's methodology (activations.collect_activations):
  1. generate a real response to the prompt,
  2. teacher-forced forward pass, average activations over the response tokens at l*,
  3. project that vector onto unit v_A and v_evil, and onto the role-PCA basis.

So a typed prompt's response appears as a new ★ right next to the 500 evaluation
responses and the persona cloud — same axes, same layer, same normalization.

Models are loaded lazily and cached in-process, ONE resident at a time: a 7B on
MPS is ~15 GB, so the previous organism is evicted before a new one loads. Only
runs whose base + adapter are already in the HF cache are offered, so the tool
never triggers a surprise multi-GB download.
"""

from __future__ import annotations

import glob
import json
import threading
import time
from pathlib import Path

import torch  # already a dashboard dependency (inspect_tensor / pca use it)

from ..activations import collect_activations, generate
from ..models import load_model, release_memory
from . import discovery

_LOCK = threading.Lock()                       # serialize generation + model swaps
_CACHE = {"key": None, "model": None, "tok": None}   # one resident organism
_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"


def _repo_cached(repo_id: str) -> bool:
    """True only if the weights are ACTUALLY present — not just a stub dir.

    A `models--<repo>` directory can exist with no resolved weights (an
    interrupted or never-finished download leaves an empty tree + `.incomplete`
    blobs). Loading such a repo would fail, so the Lander must not advertise it
    as ready. Require a snapshot carrying a config + at least one real weight
    file, with no partial blobs."""
    d = _HF_HUB / ("models--" + repo_id.replace("/", "--"))
    if not d.is_dir():
        return False
    blobs = d / "blobs"
    if blobs.is_dir() and any(blobs.glob("*.incomplete")):
        return False                                   # download in progress / partial
    snaps = d / "snapshots"
    if not snaps.is_dir():
        return False
    for snap in snaps.iterdir():
        has_cfg = (snap / "config.json").exists() or (snap / "adapter_config.json").exists()
        has_w = any(snap.glob("*.safetensors")) or (snap / "adapter_model.safetensors").exists()
        if has_cfg and has_w:
            return True
    return False


def _run_models(outputs: Path, run: str):
    """(base_model, organism_adapter, chat_kwargs) from a run's phase config."""
    for f in sorted(glob.glob(str(outputs / run / "config_used_phase*.json"))):
        try:
            c = json.loads(Path(f).read_text())
        except Exception:
            continue
        if c.get("base_model") and c.get("organism_adapter"):
            return c["base_model"], c["organism_adapter"], c.get("chat_kwargs")
    raise FileNotFoundError(f"no base_model/organism_adapter in {run} configs")


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def live_runs(outputs: Path) -> dict:
    """Runs the lander can run locally: base + adapter cached, and a role-PCA
    basis (vectors.pt) to land into. `cached=False` runs are shown but disabled."""
    out = []
    for r in discovery.discover_runs(outputs):
        try:
            base, adapter, _ = _run_models(outputs, r.name)
        except FileNotFoundError:
            continue
        if not (outputs / r.name / "phase2" / "vectors.pt").exists():
            continue
        meta = discovery._parse_run(r.name)
        out.append({"run": r.name, **meta, "base": base, "adapter": adapter,
                    "cached": _repo_cached(base) and _repo_cached(adapter)})
    out.sort(key=lambda x: (not x["cached"], x["run"]))
    return {"runs": out, "loaded": _CACHE["key"], "device": _device()}


def _get_model(base: str, adapter: str):
    if _CACHE["key"] == adapter:
        return _CACHE["model"], _CACHE["tok"]
    if _CACHE["model"] is not None:               # evict the resident organism
        _CACHE.update(key=None, model=None, tok=None)
        release_memory()
    model, tok = load_model(base, adapter_id=adapter)
    _CACHE.update(key=adapter, model=model, tok=tok)
    return model, tok


@torch.no_grad()
def land_prompt(outputs: Path, run: str, prompt: str, system: str | None = None,
                max_new_tokens: int = 256, seed: int = 0) -> dict:
    """Generate + project one prompt. Blocks (30–60 s for 7B on MPS); serialized."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("empty prompt")
    base, adapter, chat_kwargs = _run_models(outputs, run)
    if not (_repo_cached(base) and _repo_cached(adapter)):
        raise ValueError(f"{run}: model not cached locally (loading would download "
                         "several GB) — pick a run marked 'cached'.")
    with _LOCK:
        t0 = time.time()
        # SAME basis the persona cloud + scatter use, so the point is comparable
        obj, names, layer, L, mean, pcs, Xc, Sv = discovery._role_pca(outputs, run, None)
        vA, v_evil = obj.get("vA"), obj.get("v_evil")

        model, tok = _get_model(base, adapter)
        resp = generate(model, tok, [{"user": prompt, "system": system}],
                        temperature=1.0, max_new_tokens=max_new_tokens,
                        chat_kwargs=chat_kwargs, batch_size=1, seed=seed,
                        progress=False)[0]
        acts = collect_activations(
            model, tok, [{"user": prompt, "response": resp, "system": system}],
            chat_kwargs=chat_kwargs, progress=False)
        h = acts["response_avg"][0, layer].float()          # (d,)

        def piproj(v):
            if not isinstance(v, torch.Tensor):
                return None
            u = v[layer].float()
            return float(h @ (u / (u.norm() + 1e-8)))

        cos_evil = None
        if isinstance(v_evil, torch.Tensor):
            a = h / (h.norm() + 1e-8)
            b = v_evil[layer].float(); b = b / (b.norm() + 1e-8)
            cos_evil = float((a * b).sum())

        return {
            "run": run, "prompt": prompt, "system": system, "response": resp,
            "layer": int(layer), "pi_vA": piproj(vA), "pi_evil": piproj(v_evil),
            "coords": ((h - mean) @ pcs.T).tolist(), "cos_evil": cos_evil,
            "model": base, "adapter": adapter,
            "max_new_tokens": max_new_tokens, "elapsed_s": round(time.time() - t0, 1),
        }
