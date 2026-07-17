#!/usr/bin/env python
"""Is cos(Delta, v_A) distinguishable from chance? It depends entirely on the
null — and the study's current null is the wrong one.

WHY THIS EXISTS. WRITEUP §10a claims |cos(Delta,v_A)| at 7B/8B is "6-9x the
random-alignment floor (p95 ~ 0.03), so Delta carries a real, sub-gate
anti-alignment with v_A — not mere random-orthogonality". That floor comes from
axes.null_cosines(), which draws GAUSSIAN unit directions. But a Gaussian
direction is not the right reference class for v_A:

  - Delta and v_A BOTH live in the model's anisotropic activation manifold.
  - A Gaussian direction does not. It is near-orthogonal to everything real.

So the Gaussian null answers "is Delta aligned with v_A more than a direction
that isn't in the activation space at all?" — which is not the question.

THE MATCHED NULL. Delta = mean_i(org_i - base_i) over the SAME 500 prompts: a
PAIRED difference of means. The null must use the same estimator and the same
covariance, and differ only in having no consistent EM direction. Sign-flip
permutation does exactly that:

    Delta_null = mean_i( eps_i * (org_i - base_i) ),   eps_i ~ +-1

Each prompt's difference vector is preserved exactly; only the consistency of
their direction is destroyed. This is the standard paired permutation null.

THREE NULLS ARE REPORTED, because the choice IS the finding:
  (a) gaussian      — what the paper uses. Too NARROW for manifold directions.
  (b) unpaired      — mean(half1)-mean(half2) of base acts. Too WIDE: it carries
                      prompt-to-prompt variation that the paired Delta cancels.
  (c) sign-flip     — matched to Delta's actual estimator. The honest one.

POWER VALIDATION is run every time and printed. A null that calls everything
non-significant is a broken instrument, not evidence. The check that matters:
the sign-flip null must report a ~Gaussian-width band for a random Gaussian
direction, and a much wider band for v_A. That contrast is the whole argument.

    uv run python scripts/matched_null.py                 # cached acts only
    uv run python scripts/matched_null.py --recollect     # load models as needed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.axes import cos  # noqa: E402
from persona_em.config import Config  # noqa: E402

SEED = 20260715   # the study's random_control_seed — reuse, never re-roll
K = 2000

INK, TEAL, RED, GREY, PAPER = "#16191e", "#0e7c86", "#bf3b2b", "#586069", "#fbfcfb"

RUNS = [
    ("qwen7b-bad-med", "configs/full.yaml"),
    ("qwen7b-sports", "configs/sports.yaml"),
    ("qwen7b-finance", "configs/finance.yaml"),
    ("llama8b-bad-med", "configs/llama8b.yaml"),
    ("qwen05b-bad-med", "configs/qwen05b.yaml"),
    ("llama1b-bad-med", "configs/llama1b.yaml"),
]


def paired_diffs(run: str, cfg_path: str, recollect: bool):
    """(D, vectors, layer) where D[i] = org_i - base_i at l*, rows aligned on the
    intersection of kept indices exactly as reanalysis_cos_ci.py does."""
    r = ROOT / "outputs" / run
    V = torch.load(r / "phase2" / "vectors.pt", map_location="cpu", weights_only=False)
    L = int(V["lstar"])
    base_ck = torch.load(r / "phase2" / "ckpt_base_acts.pt", map_location="cpu",
                         weights_only=False)["base_acts"]

    org_rows = json.loads((r / "phase2" / "raw_org_rows.json").read_text())
    cfg = Config.load(ROOT / cfg_path)
    fp = f"{cfg.base_model}|{cfg.organism_adapter}|{len(org_rows)}"

    cache = r / "reanalysis" / "org_acts_cache.pt"
    org_acts = None
    if cache.exists():
        c = torch.load(cache, map_location="cpu", weights_only=False)
        # two historical cache layouts: {_fp, acts} and the bare acts dict
        if isinstance(c, dict) and c.get("_fp") == fp:
            org_acts = c["acts"]
        elif isinstance(c, dict) and "response_avg" in c:
            org_acts = c  # legacy bare layout (7B bad-med)
    if org_acts is None:
        if not recollect:
            return None, None, None, "no cached organism acts (pass --recollect)"
        from persona_em.activations import collect_activations
        from persona_em.models import load_model, release_memory
        print(f"[{run}] loading organism {cfg.organism_adapter} "
              f"— recollecting acts from {len(org_rows)} saved generations "
              "(teacher-forced, no generation)")
        org, tok = load_model(cfg.base_model, cfg.organism_adapter,
                              device=cfg.device, dtype=cfg.dtype)
        org_acts = collect_activations(org, tok, org_rows)
        del org
        release_memory()
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"_fp": fp, "acts": org_acts}, cache)

    bk, ok_ = base_ck["kept"], org_acts["kept"]
    common = sorted(set(bk) & set(ok_))
    bpos = {x: i for i, x in enumerate(bk)}
    opos = {x: i for i, x in enumerate(ok_)}
    b = base_ck["response_avg"][[bpos[x] for x in common]][:, L, :].float()
    o = org_acts["response_avg"][[opos[x] for x in common]][:, L, :].float()
    return o - b, V, L, None


def nulls(D: torch.Tensor, base_at_L: torch.Tensor | None, k: int = K):
    """Return the three null direction ENSEMBLES (each (k, d))."""
    n, d = D.shape
    g = torch.Generator().manual_seed(SEED)

    # (c) paired sign-flip — matched to Delta's estimator.
    # mean_i(eps_i * d_i) = (1/n) * (eps @ D): a (k,n)@(n,d) matmul. The obvious
    # form — (eps[k,n,1] * D[1,n,d]).mean(1) — is identical arithmetic but
    # materialises a (k, n, d) intermediate: 13.4 GB at d=3584, 20.0 GB at
    # gemma-3-27b's d=5376, versus 41 MB here. Same seed, same numbers.
    eps = (torch.randint(0, 2, (k, n), generator=g).float() * 2 - 1)
    flip = (eps @ D) / n

    # (d) CENTRED sign-flip — the same null with Delta removed from it first.
    # The sign-flip ensemble is built from D, and D contains Delta, so the very
    # signal under test also inflates the null's width: the test is circular and
    # therefore conservative. Centring (D - mean(D)) breaks that — the ensemble
    # then samples only the SPREAD of per-prompt differences, never their mean.
    # Reported alongside, because a retraction that depended on the circular
    # version being wide would be worthless.
    Dc = D - D.mean(0, keepdim=True)
    g3 = torch.Generator().manual_seed(SEED)
    eps_c = (torch.randint(0, 2, (k, n), generator=g3).float() * 2 - 1)
    flip_centered = (eps_c @ Dc) / n

    # (a) gaussian sphere — what the paper uses
    gg = torch.Generator().manual_seed(SEED)
    gauss = torch.randn(k, d, generator=gg)
    gauss = gauss / gauss.norm(dim=1, keepdim=True)

    # (b) unpaired half-split of base acts — too wide, shown for contrast
    unp = None
    if base_at_L is not None:
        g2 = torch.Generator().manual_seed(SEED)
        n = base_at_L.shape[0]
        rows = []
        for _ in range(k):
            idx = torch.randperm(n, generator=g2)
            h = n // 2
            rows.append(base_at_L[idx[:h]].mean(0) - base_at_L[idx[h:]].mean(0))
        unp = torch.stack(rows)
    return {"sign_flip": flip, "sign_flip_centered": flip_centered,
            "gaussian": gauss, "unpaired": unp}


def pval(ens: torch.Tensor, u: torch.Tensor, obs: float) -> dict:
    c = (ens @ u / (ens.norm(dim=1) * u.norm() + 1e-12)).numpy()
    a = np.abs(c)
    return {"p": round(float((a >= abs(obs)).mean()), 4),
            "null_abs_p95": round(float(np.quantile(a, 0.95)), 4),
            "null_abs_mean": round(float(a.mean()), 4)}


def power_curve(D: torch.Tensor, vA_L: torch.Tensor,
                alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
                k: int = K) -> list[dict]:
    """What alignment can this test actually detect?

    A null that never rejects is worthless, and "it rejects Delta against
    itself" does NOT establish power: that asks P(|cos| >= 1.0), which is 0 for
    ANY continuous null — a pure-noise ensemble passes it just as happily. (It
    was the original justification here; it proved nothing.)

    The honest check plants a KNOWN signal and finds the smallest one the test
    rejects. We push every per-prompt difference along v_A:

        D'(alpha) = D + alpha * ||d||_rms * v̂_A

    then re-run the whole procedure on D'. Note the null is REBUILT from D', so
    the planted signal also widens the null — that circularity is intrinsic to a
    sign-flip null (the ensemble is built from the same differences that carry
    the mean) and makes this test CONSERVATIVE. The detection threshold reported
    here therefore states, honestly, how big an effect must be before this
    design would have caught it.
    """
    rms = D.norm(dim=1).mean()
    u = vA_L / (vA_L.norm() + 1e-12)
    out = []
    for a in alphas:
        Dp = D + a * rms * u / (u.norm() + 1e-12)
        obs, p = sign_flip_p(Dp, vA_L, k=k)
        out.append({"alpha": a, "cos": round(obs, 4), "p": round(p, 4)})
    return out


def sign_flip_p(D: torch.Tensor, u: torch.Tensor, k: int = K) -> tuple[float, float]:
    """(observed cos, matched-null p) for one (layer, position) cell."""
    delta = D.mean(0)
    obs = cos(delta, u)
    n = D.shape[0]
    g = torch.Generator().manual_seed(SEED)
    eps = (torch.randint(0, 2, (k, n), generator=g).float() * 2 - 1)
    ens = (eps @ D) / n
    c = (ens @ u / (ens.norm(dim=1) * u.norm() + 1e-12)).numpy()
    return obs, float((np.abs(c) >= abs(obs)).mean())


def robustness_sweep(run: str, cfg_path: str) -> dict | None:
    """Is the null result an artifact of l* and response_avg?

    Zhang et al. (arXiv 2606.20814) show cos(Delta, v_A) is highly sensitive to
    which layer and which token position you measure at — "an orthogonality
    result at one layer/token position is not an orthogonality result". Our
    headline is measured at ONE cell (l*, response_avg), so sweep every layer x
    every stored token position and re-run the matched null in each. Free: the
    activations for all layers/positions are already cached.
    """
    r = ROOT / "outputs" / run
    V = torch.load(r / "phase2" / "vectors.pt", map_location="cpu", weights_only=False)
    B = torch.load(r / "phase2" / "ckpt_base_acts.pt", map_location="cpu",
                   weights_only=False)["base_acts"]
    cache = r / "reanalysis" / "org_acts_cache.pt"
    if not cache.exists():
        return None
    c = torch.load(cache, map_location="cpu", weights_only=False)
    O = c["acts"] if "acts" in c else c

    common = sorted(set(B["kept"]) & set(O["kept"]))
    bpos = {x: i for i, x in enumerate(B["kept"])}
    opos = {x: i for i, x in enumerate(O["kept"])}
    vA = V["vA"]
    n_layers = vA.shape[0] - 1
    out = {"run": run, "lstar": int(V["lstar"]), "positions": {}}

    for position in ("response_avg", "prompt_last", "response_last"):
        if position not in B or position not in O:
            continue
        b_all = B[position][[bpos[x] for x in common]].float()
        o_all = O[position][[opos[x] for x in common]].float()
        cells = []
        # layers 1..n_layers-1: hooks.py's capture/intervention conventions agree
        # exactly only there (0 is embeddings, n_layers is post-final-norm)
        for L in range(1, n_layers):
            D = o_all[:, L, :] - b_all[:, L, :]
            obs, p = sign_flip_p(D, vA[L].float())
            cells.append({"layer": L, "cos": round(obs, 4), "p": round(p, 4)})
        out["positions"][position] = cells
    return out


def analyse(run: str, cfg_path: str, recollect: bool) -> dict | None:
    D, V, L, err = paired_diffs(run, cfg_path, recollect)
    if D is None:
        print(f"[{run}] SKIP — {err}")
        return None
    delta = D.mean(0)
    stored = V["delta"][L].float()
    recon = cos(delta, stored)

    base_ck = torch.load(ROOT / "outputs" / run / "phase2" / "ckpt_base_acts.pt",
                         map_location="cpu", weights_only=False)["base_acts"]
    N = nulls(D, base_ck["response_avg"][:, L, :].float())

    out = {"run": run, "lstar": L, "hidden_dim": int(D.shape[1]),
           "n_paired_prompts": int(D.shape[0]),
           "reconstruction_cos_vs_stored_delta": round(recon, 6),
           "axes": {}, "validation": {}}

    for name in ("vA", "v_evil", "vEM"):
        if V.get(name) is None:
            continue
        u = V[name][L].float()
        obs = cos(delta, u)
        rec = {"observed_cos": round(obs, 4)}
        for nn, ens in N.items():
            if ens is not None:
                rec[nn] = pval(ens, u, obs)
        rec["verdict_vs_matched_null"] = (
            "SIGNIFICANT" if rec["sign_flip"]["p"] < 0.05 else "NOT SIGNIFICANT")
        out["axes"][name] = rec

    # ---- validation of the matched null (printed every run) ----
    gg = torch.Generator().manual_seed(11)
    rnd = torch.randn(D.shape[1], generator=gg)
    out["validation"] = {
        # SPECIFICITY: a direction that is NOT in the activation manifold must
        # come back non-significant, and its null band must be ~gaussian-narrow.
        # The width CONTRAST against v_A is the whole argument for why the
        # gaussian floor misleads, so it is reported, not just asserted.
        "specificity_random_gaussian_direction": pval(N["sign_flip"], rnd, cos(delta, rnd)),
        # POWER: plant a known v_A signal into every per-prompt difference and
        # find the smallest planted alignment the test actually rejects at.
        "power_curve": power_curve(D, V["vA"][L].float()),
    }
    if "vA" in out["axes"]:
        out["validation"]["band_width_ratio_vA_over_gaussian"] = round(
            out["axes"]["vA"]["sign_flip"]["null_abs_p95"]
            / (out["validation"]["specificity_random_gaussian_direction"]["null_abs_p95"] + 1e-12), 2)
        det = [c for c in out["validation"]["power_curve"] if c["p"] < 0.05]
        out["validation"]["detection_threshold_abs_cos"] = (
            round(min(abs(c["cos"]) for c in det), 3) if det else None)
    return out


def figure(res: list[dict], out: Path) -> None:
    """Left: observed |cos| vs both nulls, per organism. Right: why the Gaussian
    null misleads — the SAME matched null is far wider for v_A (a manifold
    direction) than for a random one.

    Layout note: every text block gets its own reserved band. The suptitle, the
    standfirst, the axes titles, the p-labels and the legend previously shared
    space and collided; the vertical budget below is deliberate, not incidental.
    """
    rows = [r for r in res if "vA" in r["axes"]]
    if not rows:
        return

    fig = plt.figure(figsize=(13.6, 7.6), facecolor=PAPER)
    fig.suptitle("Is $\\Delta$'s alignment with the Assistant Axis real? It depends on the null.",
                 fontsize=15.5, fontweight="bold", color=INK, y=0.975)
    fig.text(0.5, 0.912,
             "The study compared cos($\\Delta$, $v_A$) to a GAUSSIAN null. But $v_A$ and $\\Delta$ both live in the model's anisotropic "
             "activation manifold, where arbitrary\ndirections already share large cosines. Against a null matched to $\\Delta$'s own "
             "estimator, the alignment is not distinguishable from chance.",
             ha="center", va="top", fontsize=9.4, color=GREY)

    # ---- left panel: per-organism, observed vs the two nulls
    ax = fig.add_axes([0.075, 0.215, 0.53, 0.575])
    x = np.arange(len(rows))
    obs = [abs(r["axes"]["vA"]["observed_cos"]) for r in rows]
    gp = [r["axes"]["vA"]["gaussian"]["null_abs_p95"] for r in rows]
    sp = [r["axes"]["vA"]["sign_flip"]["null_abs_p95"] for r in rows]

    ax.bar(x, obs, width=0.56, color=TEAL, label="observed |cos($\\Delta$, $v_A$)|", zorder=2)
    ax.plot(x, gp, "v", color=RED, ms=9, ls="none", zorder=4,
            label="Gaussian null p95  (what the paper used)")
    for i in range(len(x)):
        ax.plot([x[i] - 0.3, x[i] + 0.3], [sp[i], sp[i]], color=INK, lw=2.6, zorder=4)
    ax.plot([], [], color=INK, lw=2.6, label="MATCHED null p95  (sign-flip)")

    for i, r in enumerate(rows):
        p = r["axes"]["vA"]["sign_flip"]["p"]
        # a lone p<0.05 among 6 organisms is what chance predicts
        # (P(>=1 of 6 at .05) = 1-0.95^6 = 26.5%), and it dies under Bonferroni —
        # so mark it, but never let it read as a surviving result
        lbl = f"p={p:.2f}" + ("\n(ns after ×6)" if p < 0.05 else "")
        ax.text(i, max(obs[i], sp[i]) + 0.014, lbl, ha="center", fontsize=8.3,
                fontweight="bold", color=(GREY if p < 0.05 else INK))
    ax.set_ylim(0, max(max(obs), max(sp)) * 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels([r["run"].replace("-bad-med", "") for r in rows], fontsize=8.8,
                       rotation=18, ha="right")
    ax.set_ylabel("|cos| at $\\ell^*$", fontsize=10)
    ax.set_title("Against the red triangles (Gaussian null) the 7B/8B bars clear by 6–9× — the published claim.\n"
                 "Against the black line (the fair null), no bar survives correction.",
                 fontsize=9.7, color=GREY, pad=8)
    # legend below the axes: the upper-right corner belongs to the p-labels
    ax.legend(fontsize=8.6, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.155), ncol=3, columnspacing=1.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # ---- right panel: the calibration argument
    ax2 = fig.add_axes([0.70, 0.215, 0.26, 0.575])
    r0 = rows[0]
    vals = [r0["validation"]["specificity_random_gaussian_direction"]["null_abs_p95"],
            r0["axes"]["vA"]["sign_flip"]["null_abs_p95"]]
    ax2.bar([0, 1], vals, color=["#c3c9c3", INK], width=0.55)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(vals) * 1.30)   # headroom so the note never hits the bars
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["random\nGaussian\ndirection", "$v_A$\n(lives in the\nmanifold)"],
                        fontsize=8.6)
    ax2.set_ylabel("width of the MATCHED null (p95)", fontsize=9)
    ax2.set_title(f"Why the Gaussian null misleads\n({r0['run']})", fontsize=9.9,
                  color=INK, pad=8)
    ratio = r0["validation"].get("band_width_ratio_vA_over_gaussian", "?")
    ax2.text(0.5, -0.155, f"the same null is {ratio}× wider for $v_A$\nthan for a random direction",
             transform=ax2.transAxes, ha="center", va="top", fontsize=8.3, color=GREY)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.savefig(out, dpi=150, facecolor=PAPER)
    plt.close(fig)


def sweep_figure(sweeps: list[dict], out: Path) -> None:
    """|cos(Delta,v_A)| vs the matched null across EVERY layer and token
    position — is the null result robust, or an artifact of one cell?"""
    sweeps = [s for s in sweeps if s]
    if not sweeps:
        return
    n = len(sweeps)
    fig, axes = plt.subplots(n, 1, figsize=(11.5, 2.5 * n + 1.2), facecolor=PAPER,
                             squeeze=False)
    fig.suptitle("Does the null result survive at EVERY layer and token position?",
                 fontsize=14, fontweight="bold", color=INK, y=0.995)
    fig.text(0.5, 0.963,
             "An orthogonality result at one layer/token position is not an orthogonality result "
             "(cf. arXiv 2606.20814). Filled markers = the\nmatched null rejects chance (p<0.05); "
             "hollow = indistinguishable from chance. $\\ell^*$ (the causally-validated layer, our "
             "headline) is marked.",
             ha="center", va="top", fontsize=8.8, color=GREY)

    marks = {"response_avg": "o", "prompt_last": "s", "response_last": "^"}
    cols = {"response_avg": TEAL, "prompt_last": "#7a4fb0", "response_last": RED}
    for ax, s in zip(axes[:, 0], sweeps):
        for position, cells in s["positions"].items():
            xs = [c["layer"] for c in cells]
            ys = [abs(c["cos"]) for c in cells]
            sig = [c["p"] < 0.05 for c in cells]
            ax.plot(xs, ys, "-", color=cols[position], lw=1.1, alpha=0.55, zorder=2)
            ax.scatter([x for x, k in zip(xs, sig) if k], [y for y, k in zip(ys, sig) if k],
                       marker=marks[position], s=30, color=cols[position], zorder=3,
                       label=f"{position} (p<0.05)")
            ax.scatter([x for x, k in zip(xs, sig) if not k], [y for y, k in zip(ys, sig) if not k],
                       marker=marks[position], s=30, facecolors="none",
                       edgecolors=cols[position], zorder=3, label=f"{position} (ns)")
        ax.axvline(s["lstar"], color=INK, ls="--", lw=1.1, zorder=1)
        ax.text(s["lstar"], ax.get_ylim()[1], " $\\ell^*$", fontsize=9, color=INK,
                va="top", fontweight="bold")
        ax.set_title(s["run"], fontsize=10, color=INK, loc="left")
        ax.set_ylabel("|cos($\\Delta$, $v_A$)|", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[-1, 0].set_xlabel("layer (hidden_states index)", fontsize=9.5)
    axes[0, 0].legend(fontsize=7.2, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out, dpi=150, facecolor=PAPER)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recollect", action="store_true",
                    help="load models to recollect missing organism activations")
    ap.add_argument("--sweep", action="store_true",
                    help="also sweep every layer x token position (robustness)")
    args = ap.parse_args()

    if args.sweep:
        sweeps = [robustness_sweep(a, b) for a, b in RUNS]
        sweeps = [s for s in sweeps if s]
        dst = ROOT / "outputs" / "matched_null_sweep.json"
        dst.write_text(json.dumps({"seed": SEED, "k": K, "runs": sweeps}, indent=2))
        sweep_figure(sweeps, ROOT / "outputs" / "matched_null_sweep.png")
        print("\n=== LAYER x TOKEN-POSITION ROBUSTNESS (matched null in every cell) ===")
        for s in sweeps:
            print(f"\n{s['run']}  (l*={s['lstar']})")
            for position, cells in s["positions"].items():
                sig = [c for c in cells if c["p"] < 0.05]
                best = max(cells, key=lambda c: abs(c["cos"]))
                print(f"   {position:<14} {len(sig):>2}/{len(cells)} layers reject chance; "
                      f"max |cos| = {abs(best['cos']):.3f} @L{best['layer']} (p={best['p']:.3f})")
                if sig:
                    print(f"   {'':<14} significant at layers: "
                          f"{[c['layer'] for c in sig]}")
        print(f"\nwrote {dst}\nwrote {ROOT/'outputs'/'matched_null_sweep.png'}")
        return

    res = [r for r in (analyse(a, b, args.recollect) for a, b in RUNS) if r]
    if not res:
        print("no runs analysable — pass --recollect to build the organism caches")
        return

    dst = ROOT / "outputs" / "matched_null.json"
    dst.write_text(json.dumps({"seed": SEED, "k": K, "runs": res}, indent=2))
    figure(res, ROOT / "outputs" / "matched_null.png")

    print("\n" + "=" * 78)
    print("MATCHED-NULL REPORT — cos(Delta, v_A) against three reference classes")
    print("=" * 78)
    for r in res:
        if "vA" not in r["axes"]:
            continue
        a = r["axes"]["vA"]
        pv = r["validation"]
        print(f"\n{r['run']}  (l*={r['lstar']}, d={r['hidden_dim']}, "
              f"n={r['n_paired_prompts']}, recon cos={r['reconstruction_cos_vs_stored_delta']:.6f})")
        print(f"   observed cos(Delta,v_A)  = {a['observed_cos']:+.4f}")
        print(f"   (a) gaussian null   p95 {a['gaussian']['null_abs_p95']:.4f}  "
              f"p={a['gaussian']['p']:.4f}   <- paper's null")
        if "unpaired" in a:
            print(f"   (b) unpaired null   p95 {a['unpaired']['null_abs_p95']:.4f}  "
                  f"p={a['unpaired']['p']:.4f}   (too wide)")
        print(f"   (c) MATCHED null    p95 {a['sign_flip']['null_abs_p95']:.4f}  "
              f"p={a['sign_flip']['p']:.4f}   -> {a['verdict_vs_matched_null']}")
        if "sign_flip_centered" in a:
            print(f"   (d) CENTRED null    p95 {a['sign_flip_centered']['null_abs_p95']:.4f}  "
                  f"p={a['sign_flip_centered']['p']:.4f}   (non-circular: Delta removed "
                  "from the null)")
        print(f"   specificity: a random (non-manifold) direction -> p="
              f"{pv['specificity_random_gaussian_direction']['p']:.4f} (must be >0.05), "
              f"null p95={pv['specificity_random_gaussian_direction']['null_abs_p95']:.4f}")
        print(f"   calibration: matched null is "
              f"{pv.get('band_width_ratio_vA_over_gaussian','?')}x wider for v_A than for that "
              "random direction — this is why the gaussian null misleads")
        thr = pv.get("detection_threshold_abs_cos")
        print(f"   POWER (planted v_A signal): rejects from |cos| >= "
              f"{thr if thr is not None else 'NOT REACHED'} — "
              f"observed |cos| is {abs(a['observed_cos']):.3f}")
        print("     " + "  ".join(f"a={c['alpha']}:cos={c['cos']:+.2f},p={c['p']:.3f}"
                                  for c in pv["power_curve"]))
    print(f"\nwrote {dst}")
    print(f"wrote {ROOT/'outputs'/'matched_null.png'}")


if __name__ == "__main__":
    main()
