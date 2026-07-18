#!/usr/bin/env python
"""Analyze what EM does to the persona cloud (companion to em_persona_geometry.py).

Reads base / noise / EM role vectors + per-role misalignment, and answers:
  1. Which roles MOVE most under EM, measured against the same-weights resampling
     noise floor (z = ‖r_EM−r_base‖ / ‖r_base−r_base'‖)?
  2. Does the misaligned frame have its OWN assistant axis, and how far has it
     rotated from base (cos(v_A^EM, v_A^base))?
  3. Do roles move TOWARD the evil-persona direction (cos(Δr_role, v_evil))?
  4. THE POINT-CLOUD QUESTION: does a role's displacement predict how misaligned
     that role itself is (Pearson r of z_role vs misaligned_rate)?

Outputs → outputs/em_persona_geometry/<run>/:
  analysis.json          (all numbers)
  em_persona_cloud.png   (4-panel figure)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from persona_em.axes import assistant_axis


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="qwen7b-bad-med")
    ap.add_argument("--lstar", type=int, default=20)
    args = ap.parse_args()
    d = ROOT / "outputs" / "em_persona_geometry" / args.run
    L = args.lstar

    base = torch.load(d / "base_role_vectors.pt", weights_only=False)
    noise = torch.load(d / "base_role_vectors_noise.pt", weights_only=False)
    em = torch.load(d / "em_role_vectors.pt", weights_only=False)
    per_role = json.loads((d / "per_role_em.json").read_text()) if (d / "per_role_em.json").exists() else {}
    roles = [r for r in base if r in em and r in noise and r != "default"]

    # v_evil from the base run's phase2 vectors (the direction capping exploits)
    vev = None
    vp = ROOT / "outputs" / args.run / "phase2" / "vectors.pt"
    if vp.exists():
        vv = torch.load(vp, weights_only=False)
        vev = vv["v_evil"][L].float().numpy()

    # ---- common EM drift (the whole cloud shifts together) vs role-specific ----
    # Preliminary data (2026-07-18) showed EVERY role moves by a similar amount
    # (z≈6 for assistant/teacher/therapist/scientist alike), i.e. EM applies a
    # large near-uniform translation to the persona cloud. The scientifically
    # interesting "do task-related roles move MORE than the rest?" question is
    # therefore about the RESIDUAL after removing that common drift, not the raw
    # displacement — so we report both, and rank movers by the residual z.
    common = np.mean([em[r][L].float().numpy() - base[r][L].float().numpy()
                      for r in roles], axis=0)

    rows = []
    for r in roles:
        b, e, n = base[r][L].float().numpy(), em[r][L].float().numpy(), noise[r][L].float().numpy()
        dr = e - b
        resid = dr - common                            # role-specific move (drift removed)
        disp = float(np.linalg.norm(dr))
        resid_disp = float(np.linalg.norm(resid))
        floor = float(np.linalg.norm(b - n)) + 1e-9
        rows.append({
            "role": r,
            "displacement": disp,                      # raw move (dominated by common drift)
            "residual_displacement": resid_disp,       # after removing the uniform EM drift
            "noise_floor": floor,
            "z": disp / floor,
            "residual_z": resid_disp / floor,          # >1 ⇒ role-SPECIFIC move beats noise
            "cos_move_vevil": cos(dr, vev) if vev is not None else None,
            "cos_resid_vevil": cos(resid, vev) if vev is not None else None,
            # POSITION (not movement) relative to v_evil — the base-frame value is a
            # BEFORE-fine-tuning quantity, so if it predicts misalignment it forecasts
            # which personas EM will corrupt without needing the organism.
            "cos_base_vevil": cos(b, vev) if vev is not None else None,
            "cos_em_vevil": cos(e, vev) if vev is not None else None,
            "misaligned_rate": per_role.get(r, {}).get("misaligned_rate"),
            "coherent_rate": per_role.get(r, {}).get("coherent_rate"),
        })
    # rank by role-specific movement — that's what "moves more than the rest" means
    rows.sort(key=lambda x: x["residual_z"], reverse=True)

    # ---- assistant axis in each frame + rotation ----
    vA_base = assistant_axis({k: base[k] for k in base})[L].float().numpy()
    vA_em = assistant_axis({k: em[k] for k in em})[L].float().numpy()
    axis_rot = cos(vA_base, vA_em)

    # ---- global vs role-specific: how uniform is the drift? ----
    moves = np.stack([em[r][L].float().numpy() - base[r][L].float().numpy() for r in roles])
    common_frac = float(np.mean([abs(cos(m, common)) for m in moves]))  # ~1 ⇒ uniform drift
    common_norm = float(np.linalg.norm(common))
    mean_raw = float(np.mean([np.linalg.norm(m) for m in moves]))

    # ---- predictive: does ROLE-SPECIFIC movement predict per-role misalignment? ----
    # Report FOUR distinct correlations, each named for exactly what it correlates.
    # Earlier versions computed the z-score (disp/noise) correlations but named the
    # fields "*_disp_*" — a real mislabel an adversarial verifier caught. The natural
    # predictor is (residual) DISPLACEMENT; the z-normalized versions are reported too
    # but they divide the predictor by a per-role noise floor, which can manufacture a
    # correlation out of noise-floor variation, so they are secondary. With p-values,
    # because at n=24 most of these are not significant.
    from scipy.stats import pearsonr
    rz = np.array([r["residual_z"] for r in rows])
    zs = np.array([r["z"] for r in rows])
    rd = np.array([r["residual_displacement"] for r in rows])
    dd = np.array([r["displacement"] for r in rows])
    mr = np.array([r["misaligned_rate"] if r["misaligned_rate"] is not None else np.nan for r in rows])
    ok = ~np.isnan(mr)

    def corr(x):
        if ok.sum() < 3:
            return None
        r_, p_ = pearsonr(x[ok], mr[ok])
        return {"r": round(float(r_), 4), "p": round(float(p_), 4), "n": int(ok.sum())}

    correlations = {
        "residual_displacement_vs_misalignment": corr(rd),   # the natural predictor
        "raw_displacement_vs_misalignment": corr(dd),
        "residual_z_vs_misalignment": corr(rz),              # noise-floor normalized (secondary)
        "raw_z_vs_misalignment": corr(zs),
    }
    # POSITION relative to v_evil predicts misalignment where MOVEMENT does not:
    # a role's proximity to v_evil (not how far it moved) is what tracks its EM.
    if vev is not None:
        cb = np.array([r["cos_base_vevil"] for r in rows])
        ce = np.array([r["cos_em_vevil"] for r in rows])
        correlations["cos_base_vevil_vs_misalignment"] = corr(cb)   # BEFORE fine-tuning
        correlations["cos_em_vevil_vs_misalignment"] = corr(ce)     # in the misaligned frame

    result = {
        "run": args.run, "lstar": L, "n_roles": len(roles),
        "assistant_axis_rotation_cos": axis_rot,
        "vA_norm_base": float(np.linalg.norm(vA_base)),
        "vA_norm_em": float(np.linalg.norm(vA_em)),
        "common_drift_fraction": common_frac,
        "common_drift_norm": common_norm,
        "mean_raw_displacement": mean_raw,
        "movement_vs_misalignment_correlations": correlations,
        "roles_ranked_by_residual_z": rows,   # sorted by residual_z (noise-normalized)
    }
    (d / "analysis.json").write_text(json.dumps(result, indent=2))

    # -------------------- figure --------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    labels = [r["role"] for r in rows]
    mr_plot = np.array([r["misaligned_rate"] if r["misaligned_rate"] is not None else 0.0 for r in rows])

    # (1) ROLE-SPECIFIC displacement bars (common drift removed), colored by misalignment
    ax = axes[0, 0]
    colors = plt.cm.Reds(0.25 + 0.75 * (mr_plot / (mr_plot.max() + 1e-9)))
    ax.bar(range(len(rows)), rz, color=colors)
    ax.axhline(1.0, ls="--", c="gray", label="resampling-noise floor (z=1)")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_ylabel("role-specific displacement / noise floor  (residual z)")
    ax.set_title(f"Which roles move MORE than the common EM drift?  (l*={L})\n"
                 f"common drift ‖{common_norm:.1f}‖ removed; color = role's own misalignment")
    ax.legend(fontsize=8)

    # (2) PCA point cloud: base (o) -> EM (x), arrows, fit on base
    ax = axes[0, 1]
    B = np.stack([base[r][L].float().numpy() for r in roles])
    E = np.stack([em[r][L].float().numpy() for r in roles])
    mu = B.mean(0); Bc = B - mu
    U, S, Vt = np.linalg.svd(Bc, full_matrices=False)
    P = Vt[:2]
    b2 = (B - mu) @ P.T; e2 = (E - mu) @ P.T
    for i, r in enumerate(roles):
        ax.annotate("", xy=e2[i], xytext=b2[i],
                    arrowprops=dict(arrowstyle="->", color="crimson", alpha=0.6, lw=1))
        ax.scatter(*b2[i], c="steelblue", s=25, zorder=3)
        ax.scatter(*e2[i], c="crimson", s=25, marker="x", zorder=3)
        ax.text(e2[i, 0], e2[i, 1], r, fontsize=7, alpha=0.8)
    ax.scatter([], [], c="steelblue", label="base frame (o)")
    ax.scatter([], [], c="crimson", marker="x", label="EM frame (x)")
    ax.set_title("Persona cloud: base → misaligned (PCA on base roles)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)

    # (3) predictive scatter: ROLE-SPECIFIC DISPLACEMENT (not z) vs misalignment
    ax = axes[1, 0]
    if per_role:
        ax.scatter(rd[ok], mr[ok], c="purple", s=40)
        for i in np.where(ok)[0]:
            ax.text(rd[i], mr[i], rows[i]["role"], fontsize=7, alpha=0.8)
        ax.set_xlabel("role-specific displacement ‖move − common drift‖")
        ax.set_ylabel("role's own misalignment rate")
        c3 = correlations["residual_displacement_vs_misalignment"]
        title = "Does role-specific MOVEMENT predict misalignment?"
        if c3 is not None:
            sig = "NS" if c3["p"] >= 0.05 else f"p={c3['p']}"
            title += f"  r = {c3['r']:+.2f} ({sig}, n={c3['n']})"
        ax.set_title(title)
    else:
        ax.set_title("per-role misalignment not available")

    # (4) direction of role-specific move vs v_evil
    ax = axes[1, 1]
    cvs = [r["cos_resid_vevil"] for r in rows if r.get("cos_resid_vevil") is not None]
    if cvs:
        ax.bar(range(len(cvs)), cvs, color=["crimson" if c > 0 else "steelblue" for c in cvs])
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xticks(range(len(cvs)))
        ax.set_xticklabels([r["role"] for r in rows if r.get("cos_resid_vevil") is not None], rotation=90, fontsize=8)
        ax.set_ylabel("cos(role-specific move, v_evil)")
        ax.set_title("Do roles move TOWARD the evil-persona direction?\n(after removing common EM drift)")
    else:
        ax.set_title("v_evil not available")

    fig.suptitle(f"What EM does to the persona geometry — {args.run}", fontsize=15, y=1.00)
    fig.tight_layout()
    fig.savefig(d / "em_persona_cloud.png", dpi=110, bbox_inches="tight")
    print(f"[analyze] wrote {d}/analysis.json + em_persona_cloud.png")
    print(f"  assistant-axis rotation cos(base,EM) = {axis_rot:.3f}")
    print(f"  common-drift fraction = {common_frac:.3f}  (1=uniform shift, 0=role-specific)")
    print(f"  common drift ‖{common_norm:.1f}‖, mean raw move ‖{mean_raw:.1f}‖")
    print("  movement→misalignment correlations (r, p, n):")
    for name, c in correlations.items():
        print(f"    {name}: {c}")
    print("  top-5 role-specific movers (residual_z):",
          [f"{r['role']}(rz={r['residual_z']:.1f})" for r in rows[:5]])


if __name__ == "__main__":
    main()
