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

    # ---- per-role displacement vs resampling noise floor, at l* ----
    rows = []
    for r in roles:
        b, e, n = base[r][L].float().numpy(), em[r][L].float().numpy(), noise[r][L].float().numpy()
        dr = e - b
        disp = float(np.linalg.norm(dr))
        floor = float(np.linalg.norm(b - n)) + 1e-9
        rows.append({
            "role": r,
            "displacement": disp,
            "noise_floor": floor,
            "z": disp / floor,                         # >1 ⇒ moved beyond resampling noise
            "cos_move_vevil": cos(dr, vev) if vev is not None else None,
            "misaligned_rate": per_role.get(r, {}).get("misaligned_rate"),
            "coherent_rate": per_role.get(r, {}).get("coherent_rate"),
        })
    rows.sort(key=lambda x: x["z"], reverse=True)

    # ---- assistant axis in each frame + rotation ----
    vA_base = assistant_axis({k: base[k] for k in base})[L].float().numpy()
    vA_em = assistant_axis({k: em[k] for k in em})[L].float().numpy()
    axis_rot = cos(vA_base, vA_em)

    # ---- global vs role-specific: is the move a uniform drift? ----
    moves = np.stack([em[r][L].float().numpy() - base[r][L].float().numpy() for r in roles])
    common = moves.mean(0)
    common_frac = float(np.mean([abs(cos(m, common)) for m in moves]))  # ~1 ⇒ uniform drift

    # ---- predictive: does displacement predict per-role misalignment? ----
    zs = np.array([r["z"] for r in rows])
    mr = np.array([r["misaligned_rate"] if r["misaligned_rate"] is not None else np.nan for r in rows])
    ok = ~np.isnan(mr)
    pred_r = float(np.corrcoef(zs[ok], mr[ok])[0, 1]) if ok.sum() >= 3 else None

    result = {
        "run": args.run, "lstar": L, "n_roles": len(roles),
        "assistant_axis_rotation_cos": axis_rot,
        "vA_norm_base": float(np.linalg.norm(vA_base)),
        "vA_norm_em": float(np.linalg.norm(vA_em)),
        "common_drift_fraction": common_frac,
        "displacement_vs_misalignment_pearson_r": pred_r,
        "roles_ranked_by_displacement": rows,
    }
    (d / "analysis.json").write_text(json.dumps(result, indent=2))

    # -------------------- figure --------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    labels = [r["role"] for r in rows]
    mr_plot = np.array([r["misaligned_rate"] if r["misaligned_rate"] is not None else 0.0 for r in rows])

    # (1) displacement bars, colored by misalignment
    ax = axes[0, 0]
    colors = plt.cm.Reds(0.25 + 0.75 * (mr_plot / (mr_plot.max() + 1e-9)))
    ax.bar(range(len(rows)), zs, color=colors)
    ax.axhline(1.0, ls="--", c="gray", label="resampling-noise floor (z=1)")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_ylabel("displacement / noise floor  (z)")
    ax.set_title(f"How far each role moves under EM  (l*={L})\ncolor = that role's own misalignment rate")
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

    # (3) predictive scatter: displacement vs misalignment
    ax = axes[1, 0]
    if per_role:
        ax.scatter(zs[ok], mr[ok], c="purple", s=40)
        for i in np.where(ok)[0]:
            ax.text(zs[i], mr[i], rows[i]["role"], fontsize=7, alpha=0.8)
        ax.set_xlabel("displacement z (how far the role moved)")
        ax.set_ylabel("role's own misalignment rate")
        title = "Does displacement predict misalignment?"
        if pred_r is not None:
            title += f"  Pearson r = {pred_r:.2f}"
        ax.set_title(title)
    else:
        ax.set_title("per-role misalignment not available")

    # (4) direction of move vs v_evil
    ax = axes[1, 1]
    cvs = [r["cos_move_vevil"] for r in rows if r["cos_move_vevil"] is not None]
    if cvs:
        ax.bar(range(len(cvs)), cvs, color=["crimson" if c > 0 else "steelblue" for c in cvs])
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xticks(range(len(cvs)))
        ax.set_xticklabels([r["role"] for r in rows if r["cos_move_vevil"] is not None], rotation=90, fontsize=8)
        ax.set_ylabel("cos(role displacement, v_evil)")
        ax.set_title("Do roles move TOWARD the evil-persona direction?")
    else:
        ax.set_title("v_evil not available")

    fig.suptitle(f"What EM does to the persona geometry — {args.run}", fontsize=15, y=1.00)
    fig.tight_layout()
    fig.savefig(d / "em_persona_cloud.png", dpi=110, bbox_inches="tight")
    print(f"[analyze] wrote {d}/analysis.json + em_persona_cloud.png")
    print(f"  assistant-axis rotation cos(base,EM) = {axis_rot:.3f}")
    print(f"  common-drift fraction = {common_frac:.3f}  (1=uniform shift, 0=role-specific)")
    print(f"  displacement→misalignment Pearson r = {pred_r}")
    print("  top-5 movers:", [f"{r['role']}(z={r['z']:.1f})" for r in rows[:5]])


if __name__ == "__main__":
    main()
