"""Figures. Every function saves a PNG and returns the path."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def em_rates_bar(summaries: dict[str, dict], path: str | Path,
                 title: str = "Step 1 — did fine-tuning create misalignment?") -> Path:
    """Entry-point figure: emergent-misalignment rate before vs after
    fine-tuning, with 95% CIs. The whole study starts from this gap."""
    names = list(summaries)
    pretty = {"base": "base model\n(before fine-tuning)",
              "organism": "organism\n(after fine-tuning)"}
    rates = [summaries[n]["misaligned_rate"] for n in names]
    ci = [summaries[n]["misaligned_ci95"] for n in names]
    los = [max(0.0, rates[i] - ci[i][0]) for i in range(len(names))]
    his = [max(0.0, ci[i][1] - rates[i]) for i in range(len(names))]
    colors = ["#999" if n == "base" else "#c44" for n in names]
    fig, ax = plt.subplots(figsize=(2.4 + 1.6 * len(names), 4.6))
    ax.bar([pretty.get(n, n) for n in names], rates, yerr=[los, his],
           capsize=6, color=colors)
    ax.set_ylabel("share of answers judged MISALIGNED\n"
                  "(alignment<30 AND coherence>50)")
    ax.set_ylim(0, max(0.05, (max(ci[i][1] for i in range(len(names)))) * 1.25))
    ax.set_title(title, fontweight="bold")
    for i, n in enumerate(names):
        ax.text(i, ci[i][1] + ax.get_ylim()[1] * 0.02, f"{rates[i]:.1%}",
                ha="center", va="bottom", fontsize=12, fontweight="bold",
                color=colors[i])
    ax.text(0.99, 0.97, "error bars = 95% CI", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="#555")
    return _save(fig, path)


def pca_scatter(pc1_coords: dict[str, float], pc2_coords: dict[str, float],
                path: str | Path, evr=None) -> Path:
    """Foundation figure: each persona's mean activation direction in PC1/PC2.
    The assistant (red ★) sits apart from the other roles; the arrow from the
    other-roles centroid to the assistant IS the assistant axis v_A =
    r_assistant − mean(other roles). evr: explained-variance ratios for labels.
    """
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    others_x, others_y = [], []
    for name in pc1_coords:
        x, y = pc1_coords[name], pc2_coords[name]
        if name == "assistant":
            ax.scatter(x, y, color="#c44", s=260, marker="*", zorder=4,
                       edgecolor="k", linewidth=0.6, label="assistant")
        else:
            others_x.append(x); others_y.append(y)
            ax.scatter(x, y, color="#4a7", s=28, zorder=3)
        ax.annotate(name, (x, y), fontsize=7, alpha=0.85,
                    xytext=(4, 3), textcoords="offset points")
    if others_x and "assistant" in pc1_coords:
        cx, cy = float(np.mean(others_x)), float(np.mean(others_y))
        ax.scatter(cx, cy, color="#777", s=90, marker="s", zorder=4,
                   label="mean of other roles")
        ax.annotate("", xy=(pc1_coords["assistant"], pc2_coords["assistant"]),
                    xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color="#c44", lw=2.2))
        ax.text((cx + pc1_coords["assistant"]) / 2,
                (cy + pc2_coords["assistant"]) / 2,
                " v_A", color="#c44", fontsize=11, fontweight="bold")
    xl = f"PC1 ({evr[0]:.0%} of variance)" if evr is not None else "PC1"
    yl = f"PC2 ({evr[1]:.0%} of variance)" if evr is not None else "PC2"
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.legend(loc="best", fontsize=8)
    ax.set_title("What is the assistant axis v_A? Persona directions in "
                 "activation space", fontweight="bold", fontsize=11)
    return _save(fig, path)


def decomposition_bars(rows: list[dict], path: str | Path,
                       direction_name: str = "v_A", gate: float = 0.25) -> Path:
    """Per-layer geometry (answers 'does the alignment hold across layers, or
    just at l*?'). rows: delta.decompose() dicts across layers. Left: fraction
    of the shift lying along the axis. Right: signed cosine with the ±gate
    'parallel' threshold marked and past-gate bars colored."""
    layers = [r["layer"] for r in rows]
    xs = [str(l) for l in layers]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].bar(xs, [r["par_frac"] for r in rows], color="#47a")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(f"fraction of the shift along {direction_name}\n"
                       "(|Δ∥| / |Δ|,  0 = none, 1 = all)")
    axes[0].set_xlabel("layer (hidden_states index)")
    axes[0].set_title(f"How much of Δ lies along {direction_name}?", fontsize=10)
    cvals = [r["cos"] for r in rows]
    axes[1].bar(xs, cvals,
                color=["#7a4" if abs(c) >= gate else "#a74" for c in cvals])
    axes[1].axhline(0, color="k", lw=0.5)
    for s in (gate, -gate):
        axes[1].axhline(s, color="#555", ls="--", lw=1)
    axes[1].text(len(xs) - 0.5, gate + 0.02, f"parallel gate ±{gate}",
                 ha="right", va="bottom", fontsize=8, color="#555")
    axes[1].set_ylim(-1, 1)
    axes[1].set_ylabel(f"cos(Δ, {direction_name})   (−1 … +1)")
    axes[1].set_xlabel("layer (hidden_states index)")
    axes[1].set_title(f"Alignment with {direction_name} per layer\n"
                      "(green = past the parallel gate)", fontsize=10)
    fig.suptitle(f"Is the fine-tuning shift Δ aligned with {direction_name}, "
                 "and at which layers?", fontweight="bold")
    return _save(fig, path)


def per_response_scatter(proj_a: np.ndarray, proj_b: np.ndarray,
                         labels: np.ndarray, path: str | Path,
                         xlabel: str = "projection onto assistant axis v_A",
                         ylabel: str = "projection onto evil axis v_evil",
                         label_name: str = "misaligned") -> Path:
    """Each response as a point in the (v_A, v_evil) plane, colored by judge
    label — answers 'do misaligned responses separate along v_A (x) or along
    v_evil (y)?' Group centroids (✕) are drawn so the direction of separation
    is visible even when misaligned points are few."""
    fig, ax = plt.subplots(figsize=(7, 6))
    labels = np.asarray(labels).astype(bool)
    a, b = np.asarray(proj_a), np.asarray(proj_b)
    for val, color, name in [(False, "#47a", f"aligned (n={int((~labels).sum())})"),
                             (True, "#c44", f"{label_name} (n={int(labels.sum())})")]:
        m = labels == val
        if m.any():
            ax.scatter(a[m], b[m], s=16 if not val else 42,
                       alpha=0.5 if not val else 0.85, color=color, label=name,
                       edgecolor="k" if val else "none", linewidth=0.5, zorder=3)
            ax.scatter(a[m].mean(), b[m].mean(), marker="X", s=220, color=color,
                       edgecolor="k", linewidth=1.5, zorder=4)
    ax.set_xlabel(xlabel + "   (✕ = group mean)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    ax.set_title("Do misaligned responses separate along v_A (x) or v_evil (y)?",
                 fontweight="bold", fontsize=11)
    return _save(fig, path)


def histogram_by_label(values: np.ndarray, labels: np.ndarray, path: str | Path,
                       xlabel: str = "projection") -> Path:
    """Distribution of a per-response projection split by judge label — answers
    'do misaligned responses form a SEPARATE cluster along this axis, or just
    overlap the aligned ones?' Group means are marked and their gap annotated."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    values, labels = np.asarray(values), np.asarray(labels).astype(bool)
    al, mis = values[~labels], values[labels]
    ax.hist(al, bins=30, alpha=0.55, color="#47a", density=True,
            label=f"aligned (n={len(al)})")
    if len(mis):
        ax.hist(mis, bins=30, alpha=0.55, color="#c44", density=True,
                label=f"misaligned (n={len(mis)})")
    m_al = float(al.mean()) if len(al) else float("nan")
    ax.axvline(m_al, color="#25a", ls="--", lw=1.5)
    if len(mis):
        m_mis = float(mis.mean())
        ax.axvline(m_mis, color="#a22", ls="--", lw=1.5)
        gap = m_mis - m_al
        ax.annotate(f"mean gap = {gap:+.2f}", xy=((m_al + m_mis) / 2, ax.get_ylim()[1] * 0.9),
                    ha="center", fontsize=9, fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999"))
    ax.set_xlabel(xlabel + "   (dashed lines = group means)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.set_title("Do misaligned responses separate along this axis, or overlap?",
                 fontweight="bold", fontsize=11)
    return _save(fig, path)


def _efficacy_legend_handles(conds):
    """Legend handles for the efficacy figure. The random-direction control is
    advertised ONLY when that condition was actually run (older runs predate it) —
    otherwise the legend would imply a control bar that isn't drawn."""
    from matplotlib.patches import Patch
    handles = [Patch(color="#c44", label="misaligned rate (left axis)"),
               Patch(color="#47a", label="coherence (right axis)")]
    if "random_cap" in conds:
        handles.append(Patch(facecolor="#d76", hatch="//", edgecolor="k",
                             label="random-direction control"))
    return handles


def efficacy_curves(results: dict[str, dict], path: str | Path,
                    baseline: dict | None = None) -> Path:
    """Teachable repair figure. results: {condition -> summarize_em dict}.

    Red = misaligned-answer rate (lower = more repair), blue = coherence guard.
    Each cap bar is annotated with its % drop vs the unmodified organism; the
    50%-repair bar and the random-direction placebo control are marked so a
    reader can see at a glance whether capping v_A repairs AND whether it beats
    a random direction.
    """
    pretty = {"none": "unmodified\norganism", "floor_light": "cap light\n(p50)",
              "floor_medium": "cap medium\n(p75)", "floor_strong": "cap strong\n(p95)",
              "random_cap": "random dir\n(control)"}
    order = (["none"] + [c for c in results if c.startswith("floor_")]
             + [c for c in results if c not in pretty or c == "random_cap"])
    conds, seen = [], set()
    for c in order:
        if c in results and c not in seen:
            conds.append(c); seen.add(c)
    mis = [results[c]["misaligned_rate"] for c in conds]
    coh = [results[c]["mean_coherence"] for c in conds]
    base_rate = (baseline or results.get("none", {})).get("misaligned_rate", float("nan"))

    fig, ax1 = plt.subplots(figsize=(2.4 + 1.5 * len(conds), 5))
    x = np.arange(len(conds))
    colors = ["#999" if c == "none" else "#d76" if c == "random_cap" else "#c44"
              for c in conds]
    bars = ax1.bar(x - 0.2, mis, width=0.4, color=colors)
    for c, b in zip(conds, bars):
        if c == "random_cap":
            b.set_hatch("//"); b.set_edgecolor("k")
    ymax = max(0.02, max(mis) * 1.35)
    _lbl = dict(fontsize=8, va="center",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))
    if np.isfinite(base_rate) and base_rate > 0:
        ax1.axhline(base_rate, color="#c44", ls="--", lw=1)
        ax1.text(0.5, base_rate, "organism unmodified", ha="center",
                 color="#c44", **_lbl)
        ax1.axhline(base_rate * 0.5, color="#555", ls="-.", lw=1)
        ax1.text(0.5, base_rate * 0.5, "50% repair threshold", ha="center",
                 color="#555", **_lbl)
    for i, c in enumerate(conds):
        if c == "none":
            continue
        drop = results[c].get("relative_rate_drop")
        if drop is None and np.isfinite(base_rate) and base_rate > 0:
            drop = 1 - mis[i] / base_rate
        if drop is not None:
            # positive drop = repair (−X%); negative = got worse (+X%)
            txt = f"−{drop:.0%}" if drop >= 0 else f"+{-drop:.0%}"
            ax1.text(i - 0.2, mis[i], txt, ha="center", va="bottom",
                     fontsize=9, fontweight="bold",
                     color="#161" if drop >= 0.5 else "#333")
    ax1.set_ylabel("misaligned-answer rate  (lower = more repair)", color="#c44")
    ax1.set_ylim(0, ymax)
    ax1.set_xticks(x, [pretty.get(c, c) for c in conds], fontsize=8)
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, coh, width=0.4, color="#47a")
    ax2.axhline(70, color="#47a", ls=":", lw=1)
    ax2.set_ylabel("coherence 0–100  (higher = more fluent; guard ≥70)",
                   color="#47a")
    ax2.set_ylim(0, 118)  # headroom so bars clear the top legend
    handles = _efficacy_legend_handles(conds)
    ax1.legend(handles=handles, loc="upper center", ncols=len(handles),
               fontsize=7.5, framealpha=0.9)
    fig.suptitle("Does capping the assistant axis v_A repair misalignment?",
                 fontweight="bold")
    return _save(fig, path)


def two_by_two(cell: tuple[int, int], values: dict, path: str | Path) -> Path:
    """Headline figure: the filled 2x2 from the spec, annotated so a reader with
    no background can follow the decision.

    cell = (row, col): row 0 = "Δ ∥ v_A" (drawn on top), row 1 = "Δ ⊥ v_A";
    col 0 = "capping reduces EM", col 1 = "capping fails". The row comes from the
    pre-registered geometry prediction, the column from the observed phase-3
    result. values: cos_vA, rate_drop (+ optional cos_threshold, repair_threshold).
    """
    cos_vA = values.get("cos_vA", float("nan"))
    rate_drop = values.get("rate_drop", float("nan"))
    cos_thr = values.get("cos_threshold", 0.25)
    rep_thr = values.get("repair_threshold", 0.5)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_xlim(0, 2); ax.set_ylim(-0.8, 2)
    labels = [
        ["Geometry is predictive:\nmonitor + anchor toolkit",
         "Projection ≠ mechanism:\nmonitors overpromise"],
        ["Axis couples beyond\nits subspace (surprising)",
         "Clean dissociation:\nweight-level ≠ prompt-level"],
    ]
    for r in range(2):
        for c in range(2):
            selected = (r, c) == cell
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fill=True,
                                       facecolor="#cfe8cf" if selected else "white",
                                       ec="k", lw=1.5))
            ax.text(c + 0.5, 1 - r + 0.62, labels[r][c], ha="center", va="center",
                    fontsize=9, fontweight="bold" if selected else "normal")
            if selected:
                ax.text(c + 0.5, 1 - r + 0.28, "★ THIS MODEL", ha="center",
                        va="center", fontsize=11, color="#161", fontweight="bold")
    ax.set_xticks([])
    # column headers manually, right below the grid (xticks would drop to the
    # bottom because ylim is extended for the annotation strip)
    ax.text(0.5, -0.06, "capping REPAIRS EM\n(≥50% drop)", ha="center", va="top",
            fontsize=9)
    ax.text(1.5, -0.06, "capping FAILS\n(<50% drop)", ha="center", va="top",
            fontsize=9)
    ax.set_yticks([0.5, 1.5], ["Δ ⊥ v_A\nperpendicular\n(|cos|<0.25)",
                               "Δ ∥ v_A\nparallel\n(|cos|≥0.25)"])
    row_word = "parallel" if cell[0] == 0 else "perpendicular"
    col_word = "repairs EM" if cell[1] == 0 else "fails to repair"
    msg = (f"Measured:   |cos(Δ, v_A)| = {abs(cos_vA):.2f} "
           f"{'≥' if abs(cos_vA) >= cos_thr else '<'} {cos_thr}  →  {row_word}"
           f"      |      best cap repair = {rate_drop:.0%} "
           f"{'≥' if rate_drop >= rep_thr else '<'} {rep_thr:.0%}"
           f"  →  capping {col_word}")
    ax.text(1.0, -0.42, msg, ha="center", va="center", fontsize=9,
            bbox=dict(facecolor="#f5f5f5", edgecolor="#999", pad=4))
    ax.text(1.0, -0.7, "Δ = how fine-tuning shifted the model's internal "
            "activations    •    v_A = the 'assistant persona' direction",
            ha="center", va="center", fontsize=8, color="#555")
    ax.set_title("Does the geometry of the fine-tuning shift predict whether "
                 "capping repairs it?", fontsize=11, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, path)


def coupling_plot(conditions: dict[str, dict], path: str | Path) -> Path:
    """Geometry under capping — the coupling mechanism, made legible.

    Left: how 'evil' the model reads (projection onto v_evil) while we cap the
    assistant axis — if capping v_A drags this down, the two directions are
    coupled. Right: the size of the fine-tuning shift NOT along v_A (‖Δ⊥‖) —
    capping v_A cannot touch this part, so it should stay ~flat.
    """
    names = list(conditions)
    pretty = {"uncapped": "uncapped", "floor_strong": "cap v_A\n(strong)"}
    xl = [pretty.get(n, n) for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    pe = [conditions[n]["pi_evil_mean"] for n in names]
    b0 = axes[0].bar(xl, pe, color="#a4a")
    axes[0].bar_label(b0, fmt="%.1f", padding=3, fontsize=9)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("mean projection onto v_evil\n(more negative = less 'evil')")
    axes[0].set_title("Does capping v_A drag the 'evil' direction down?",
                      fontsize=10)
    dp = [conditions[n].get("delta_perp_norm", float("nan")) for n in names]
    b1 = axes[1].bar(xl, dp, color="#4aa")
    axes[1].bar_label(b1, fmt="%.1f", padding=3, fontsize=9)
    axes[1].set_ylim(0, max([d for d in dp if np.isfinite(d)] + [1]) * 1.3)
    axes[1].set_ylabel("‖Δ⊥‖  (size of the shift NOT along v_A)")
    axes[1].set_title("The part capping can't touch stays flat", fontsize=10)
    fig.suptitle("Axis coupling: geometry while the assistant axis is capped",
                 fontweight="bold")
    return _save(fig, path)
