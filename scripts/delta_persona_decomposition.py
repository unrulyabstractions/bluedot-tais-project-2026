#!/usr/bin/env python
"""If the EM shift Delta is NOT along the Assistant Axis, what IS it along?

Three questions, all answerable from committed vectors.pt — no GPU, no judge:

  Q1  Which persona does Delta point toward?  For every role X we build the
      SAME axis the study builds for 'assistant': v_X = r_X - mean(r_i != X)
      (axes.assistant_axis is already parameterised by assistant_key). Note
      v_X = (24/23)(r_X - mean_all), i.e. the role axes ARE the centred role
      vectors up to positive scale — so "cos(Delta, v_X)" is exactly "does
      Delta point at persona X's corner of the persona simplex".

  Q2  How much of Delta lives in persona space AT ALL?  Project Delta onto the
      span of the centred role vectors (<= 23 dims of a `hidden_dim` space) and
      report the retained norm fraction. A random direction retains
      sqrt(23/hidden_dim) ~ 0.08 at 3584 dims, so the null is NOT zero and must
      be computed, not assumed. This is the quantitative form of the study's
      core question: is EM a persona shift or not?

  Q3  Do different EM objectives share a direction?  cos(Delta_i, Delta_j) for
      organisms on the SAME base model (cross-architecture is meaningless: the
      residual streams are different spaces and different dimensions).

Every statistic is reported against a seeded random-direction null, because at
these dimensions "small cosine" and "chance cosine" are easy to confuse.

    uv run python scripts/delta_persona_decomposition.py
"""

from __future__ import annotations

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

from persona_em.axes import assistant_axis, cos  # noqa: E402
from persona_em.roles import DEFAULT_KEY  # noqa: E402

SEED = 20260715  # the study's random_control_seed — reuse, never re-roll
K_NULL = 2000

INK, TEAL, RED, GREY, PAPER = "#16191e", "#0e7c86", "#bf3b2b", "#586069", "#fbfcfb"


def role_axes(role_vectors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """v_X for every role X, built exactly like v_A (default excluded)."""
    roles = [k for k in role_vectors if k != DEFAULT_KEY]
    return {r: assistant_axis(role_vectors, assistant_key=r) for r in roles}


def persona_subspace_fraction(delta_l: torch.Tensor,
                              role_vectors: dict[str, torch.Tensor],
                              layer: int, seed: int = SEED,
                              k: int = K_NULL) -> dict:
    """Fraction of ||Delta|| retained when projected onto the persona subspace,
    plus the random-direction null for that same subspace.

    The subspace is span{r_X - mean_all}, which has rank <= n_roles - 1. We get
    an orthonormal basis via SVD rather than assuming the role vectors are
    independent (they are not, and a naive pinv would be ill-conditioned).
    """
    names = [k for k in role_vectors if k != DEFAULT_KEY]
    X = torch.stack([role_vectors[k][layer].float() for k in names])  # (n, d)
    Xc = X - X.mean(dim=0, keepdim=True)                              # centred
    # orthonormal basis of the row space; rank <= n-1
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    tol = S.max() * max(Xc.shape) * torch.finfo(S.dtype).eps
    rank = int((S > tol).sum())
    B = Vh[:rank]                                                     # (rank, d)

    def frac(v: torch.Tensor) -> float:
        v = v.float()
        return float((B @ v).norm() / (v.norm() + 1e-12))

    obs = frac(delta_l)

    g = torch.Generator().manual_seed(int(seed))
    R = torch.randn(k, delta_l.shape[0], generator=g)
    R = R / (R.norm(dim=1, keepdim=True) + 1e-8)
    null = ((R @ B.T).norm(dim=1)).numpy()  # rows are unit norm already

    return {
        "subspace_rank": rank,
        "hidden_dim": int(delta_l.shape[0]),
        "delta_frac_in_persona_space": round(obs, 4),
        "null_mean": round(float(null.mean()), 4),
        "null_p95": round(float(np.quantile(null, 0.95)), 4),
        "analytic_null_sqrt_rank_over_d": round(float(np.sqrt(rank / delta_l.shape[0])), 4),
        "enrichment_vs_null_mean": round(obs / float(null.mean()), 3),
        "p_value_vs_null": round(float((null >= obs).mean()), 4),
    }


def null_abs_cos(d: int, seed: int = SEED, k: int = K_NULL) -> dict:
    """|cos| between a fixed vector and k random unit directions in R^d.
    Direction-independent, so we can compute it once per dimensionality."""
    g = torch.Generator().manual_seed(int(seed) + 1)
    R = torch.randn(k, d, generator=g)
    R = R / (R.norm(dim=1, keepdim=True) + 1e-8)
    e = torch.zeros(d)
    e[0] = 1.0
    c = (R @ e).abs().numpy()
    return {"p95": float(np.quantile(c, 0.95)), "mean": float(c.mean())}


def analyse_run(run: str) -> dict | None:
    p = ROOT / "outputs" / run / "phase2" / "vectors.pt"
    if not p.exists():
        return None
    V = torch.load(p, map_location="cpu", weights_only=False)
    rv, delta, l = V["role_vectors"], V["delta"], int(V["lstar"])
    d = delta.shape[-1]

    axes = role_axes(rv)
    nb = null_abs_cos(d)
    cosines = {r: round(cos(delta[l], axes[r][l]), 4) for r in axes}

    out = {
        "run": run,
        "lstar": l,
        "hidden_dim": d,
        "delta_norm_at_lstar": round(float(delta[l].norm()), 3),
        "null_abs_cos_p95": round(nb["p95"], 4),
        "cos_delta_role_axis": cosines,
        "ranked_by_abs": sorted(cosines.items(), key=lambda kv: -abs(kv[1])),
        "n_roles_beating_null_p95": sum(1 for v in cosines.values()
                                        if abs(v) > nb["p95"]),
        "persona_subspace": persona_subspace_fraction(delta[l], rv, l),
    }
    for name in ("v_evil", "vEM"):
        if V.get(name) is not None:
            out[f"cos_delta_{name}"] = round(cos(delta[l], V[name][l]), 4)
    return out


def cross_organism(runs: list[str]) -> list[dict]:
    """cos(Delta_i, Delta_j) within each base-model family."""
    loaded = {}
    for r in runs:
        p = ROOT / "outputs" / r / "phase2" / "vectors.pt"
        if p.exists():
            V = torch.load(p, map_location="cpu", weights_only=False)
            loaded[r] = (V["delta"], int(V["lstar"]), V["delta"].shape[-1], V["vA"])
    rows = []
    names = sorted(loaded)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            da, la, dda, _ = loaded[a]
            db, lb, ddb, _ = loaded[b]
            if dda != ddb:
                continue  # different residual streams — not comparable
            if la != lb:
                continue  # compare at a shared l* only
            rows.append({
                "a": a, "b": b, "layer": la, "hidden_dim": dda,
                "cos_delta_delta": round(cos(da[la], db[lb]), 4),
                "null_p95": round(null_abs_cos(dda)["p95"], 4),
            })
    return rows


def figure(results: list[dict], cross: list[dict], out: Path) -> None:
    """Two panels: (left) which persona Delta points at, for the 7B organisms;
    (right) how much of Delta is in persona space, all runs, vs the null."""
    seven = [r for r in results if r["hidden_dim"] == 3584]
    if not seven:
        seven = results[:3]

    fig = plt.figure(figsize=(13.5, 7.4), facecolor=PAPER)
    fig.suptitle("If the EM shift $\\Delta$ is not along the Assistant Axis, what IS it along?",
                 fontsize=15, fontweight="bold", color=INK, y=0.98)
    fig.text(0.5, 0.925,
             "Left: $\\Delta$'s cosine with every persona axis $v_X = r_X - \\mathrm{mean}(r_{i \\neq X})$, built exactly like $v_A$.  "
             "Right: how much of $\\Delta$'s length lies in persona space at all.",
             ha="center", fontsize=9.5, color=GREY)

    # ---- left: per-role cosines for the headline organism ----
    ax = fig.add_axes([0.16, 0.09, 0.34, 0.80])
    r0 = seven[0]
    items = sorted(r0["cos_delta_role_axis"].items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    band = r0["null_abs_cos_p95"]
    colors = [RED if abs(v) > band else "#c3c9c3" for v in vals]
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, height=0.72)
    ax.axvspan(-band, band, color=GREY, alpha=0.16, zorder=0)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("cos($\\Delta$, $v_X$)  at $\\ell^*$", fontsize=10)
    ax.set_title(f"{r0['run']}  ($\\ell^*$={r0['lstar']})", fontsize=10.5, color=INK)
    ax.text(0.02, 0.02, f"grey band = random-direction |cos| p95 = {band:.3f}\n"
                        f"(bars inside it are indistinguishable from chance)",
            transform=ax.transAxes, fontsize=7.6, color=GREY, va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # ---- right: persona-subspace norm fraction, all runs ----
    ax2 = fig.add_axes([0.60, 0.55, 0.36, 0.34])
    runs = [r["run"].replace("-bad-med", "") for r in results]
    obs = [r["persona_subspace"]["delta_frac_in_persona_space"] for r in results]
    nul = [r["persona_subspace"]["null_mean"] for r in results]
    x = np.arange(len(runs))
    ax2.bar(x - 0.19, obs, width=0.38, color=TEAL, label="$\\Delta$")
    ax2.bar(x + 0.19, nul, width=0.38, color="#c3c9c3", label="random direction")
    ax2.set_xticks(x)
    ax2.set_xticklabels(runs, fontsize=8, rotation=20, ha="right")
    ax2.set_ylabel("fraction of $\\|\\Delta\\|$ in\npersona subspace", fontsize=9)
    ax2.legend(fontsize=8, frameon=False)
    ax2.set_title("Is EM a persona shift at all?", fontsize=10.5, color=INK)
    for i, r in enumerate(results):
        ax2.text(i - 0.19, obs[i] + 0.008,
                 f"{r['persona_subspace']['enrichment_vs_null_mean']:.1f}x",
                 ha="center", fontsize=7.5, color=TEAL, fontweight="bold")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # ---- right-bottom: cross-organism Delta agreement ----
    ax3 = fig.add_axes([0.60, 0.09, 0.36, 0.32])
    if cross:
        lab = [f"{c['a'].replace('qwen7b-','').replace('-bad-med','')}\nvs\n{c['b'].replace('qwen7b-','').replace('-bad-med','')}"
               for c in cross]
        vv = [c["cos_delta_delta"] for c in cross]
        nn = cross[0]["null_p95"]
        ax3.bar(np.arange(len(vv)), vv, color=RED, width=0.6)
        ax3.axhspan(-nn, nn, color=GREY, alpha=0.16, zorder=0)
        ax3.set_xticks(np.arange(len(lab)))
        ax3.set_xticklabels(lab, fontsize=7.5)
        ax3.set_ylabel("cos($\\Delta_i$, $\\Delta_j$)", fontsize=9)
        ax3.set_ylim(0, 1)
        ax3.set_title("Do different EM objectives share a direction?",
                      fontsize=10.5, color=INK)
        for i, v in enumerate(vv):
            ax3.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5,
                     fontweight="bold", color=RED)
        ax3.text(0.98, 0.06, f"chance |cos| p95 = {nn:.3f}", transform=ax3.transAxes,
                 fontsize=7.6, color=GREY, ha="right")
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)

    fig.savefig(out, dpi=150, facecolor=PAPER)
    plt.close(fig)


def main() -> None:
    runs = ["qwen7b-bad-med", "qwen7b-sports", "qwen7b-finance",
            "llama8b-bad-med", "qwen05b-bad-med", "llama1b-bad-med"]
    results = [r for r in (analyse_run(x) for x in runs) if r]
    cross = cross_organism(runs)

    out = {"seed": SEED, "k_null": K_NULL, "runs": results,
           "cross_organism_delta": cross}
    dst = ROOT / "outputs" / "delta_persona_decomposition.json"
    dst.write_text(json.dumps(out, indent=2))

    png = ROOT / "outputs" / "delta_persona_decomposition.png"
    figure(results, cross, png)

    # ---- console report ----
    for r in results:
        ps = r["persona_subspace"]
        print(f"\n=== {r['run']}  (l*={r['lstar']}, d={r['hidden_dim']}) ===")
        print(f"  persona subspace: rank {ps['subspace_rank']}, "
              f"||proj Delta||/||Delta|| = {ps['delta_frac_in_persona_space']:.3f} "
              f"vs null {ps['null_mean']:.3f} "
              f"({ps['enrichment_vs_null_mean']:.2f}x, p={ps['p_value_vs_null']:.4f})")
        print(f"  random |cos| p95 = {r['null_abs_cos_p95']:.4f}; "
              f"{r['n_roles_beating_null_p95']}/24 role axes beat it")
        print("  top |cos| role axes:")
        for name, v in r["ranked_by_abs"][:6]:
            flag = "*" if abs(v) > r["null_abs_cos_p95"] else " "
            print(f"     {flag} {name:<16} {v:+.4f}")
    if cross:
        print("\n=== cross-organism Delta agreement (same base model only) ===")
        for c in cross:
            print(f"  cos(Delta_{c['a']}, Delta_{c['b']}) = {c['cos_delta_delta']:+.4f} "
                  f"(chance p95 {c['null_p95']:.4f})")
    print(f"\nwrote {dst}\nwrote {png}")


if __name__ == "__main__":
    main()
