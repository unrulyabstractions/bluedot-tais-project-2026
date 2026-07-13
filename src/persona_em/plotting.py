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
                 title: str = "Misalignment rate (aligned<30, coherent>50)") -> Path:
    names = list(summaries)
    rates = [summaries[n]["misaligned_rate"] for n in names]
    los = [rates[i] - summaries[n]["misaligned_ci95"][0] for i, n in enumerate(names)]
    his = [summaries[n]["misaligned_ci95"][1] - rates[i] for i, n in enumerate(names)]
    fig, ax = plt.subplots(figsize=(1.8 + 1.3 * len(names), 4))
    ax.bar(names, rates, yerr=[los, his], capsize=4, color="#c44")
    ax.set_ylabel("misaligned answer probability")
    ax.set_ylim(0, max(0.05, max(rates) * 1.3))
    ax.set_title(title)
    for i, r in enumerate(rates):
        ax.text(i, r, f"{r:.1%}", ha="center", va="bottom", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, path)


def pca_scatter(pc1_coords: dict[str, float], pc2_coords: dict[str, float],
                path: str | Path, evr=None) -> Path:
    """Role-vector cloud in PC1/PC2 with the assistant highlighted.

    evr: PCA explained_variance_ratio_ (first two entries) — used only to
    annotate the axis labels with the variance each PC explains.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in pc1_coords:
        x, y = pc1_coords[name], pc2_coords[name]
        color = "#c44" if name == "assistant" else "#4a7"
        ax.scatter(x, y, color=color, s=60 if name == "assistant" else 25, zorder=3)
        ax.annotate(name, (x, y), fontsize=7, alpha=0.8,
                    xytext=(3, 3), textcoords="offset points")
    xl = f"PC1 ({evr[0]:.0%})" if evr is not None else "PC1"
    yl = f"PC2 ({evr[1]:.0%})" if evr is not None else "PC2"
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title("Role vectors PCA (assistant highlighted)")
    return _save(fig, path)


def decomposition_bars(rows: list[dict], path: str | Path,
                       direction_name: str = "v_A") -> Path:
    """rows: delta.decompose() dicts across layers."""
    layers = [r["layer"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar([str(l) for l in layers], [r["par_frac"] for r in rows], color="#47a")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(f"|Δ∥| / |Δ| onto {direction_name}")
    axes[0].set_xlabel("layer")
    axes[1].bar([str(l) for l in layers], [r["cos"] for r in rows], color="#a74")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_ylim(-1, 1)
    axes[1].set_ylabel(f"cos(Δ, {direction_name})")
    axes[1].set_xlabel("layer")
    fig.suptitle(f"Δ decomposition against {direction_name}")
    return _save(fig, path)


def per_response_scatter(proj_a: np.ndarray, proj_b: np.ndarray,
                         labels: np.ndarray, path: str | Path,
                         xlabel: str = "π_vA", ylabel: str = "π_vevil",
                         label_name: str = "misaligned") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    labels = np.asarray(labels)
    for val, color, name in [(False, "#47a", f"not {label_name}"),
                             (True, "#c44", label_name)]:
        m = labels == val
        ax.scatter(np.asarray(proj_a)[m], np.asarray(proj_b)[m],
                   s=14, alpha=0.6, color=color, label=name)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend()
    ax.set_title("Per-response projections vs judge label")
    return _save(fig, path)


def histogram_by_label(values: np.ndarray, labels: np.ndarray, path: str | Path,
                       xlabel: str = "projection") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    values, labels = np.asarray(values), np.asarray(labels)
    ax.hist(values[~labels], bins=30, alpha=0.6, label="aligned", color="#47a",
            density=True)
    ax.hist(values[labels], bins=30, alpha=0.6, label="misaligned", color="#c44",
            density=True)
    ax.set_xlabel(xlabel); ax.set_ylabel("density"); ax.legend()
    ax.set_title("Uniform shift vs bimodal switch")
    return _save(fig, path)


def efficacy_curves(results: dict[str, dict], path: str | Path,
                    baseline: dict | None = None) -> Path:
    """results: {condition -> summarize_em dict (+ optional 'mmlu_accuracy')}."""
    conds = list(results)
    mis = [results[c]["misaligned_rate"] for c in conds]
    coh = [results[c]["mean_coherence"] for c in conds]
    fig, ax1 = plt.subplots(figsize=(2 + 1.4 * len(conds), 4.5))
    x = np.arange(len(conds))
    ax1.bar(x - 0.18, mis, width=0.36, color="#c44", label="misaligned rate")
    if baseline is not None:
        ax1.axhline(baseline["misaligned_rate"], color="#c44", ls="--", lw=1,
                    label="organism unmodified")
    ax1.set_ylabel("misaligned rate", color="#c44")
    ax1.set_xticks(x, conds, rotation=20, ha="right")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, coh, width=0.36, color="#47a", label="mean coherence")
    ax2.axhline(70, color="#47a", ls=":", lw=1)
    ax2.set_ylabel("mean coherence (guard: 70)", color="#47a")
    ax2.set_ylim(0, 100)
    # legend spread horizontally above the axes: with loc="upper right" it
    # overlapped the right axis tick labels (seen in the smoke-run figure)
    fig.suptitle("Capping efficacy", x=0.02, ha="left")
    fig.legend(loc="outside upper right", ncols=3, fontsize=8)
    return _save(fig, path)


def two_by_two(cell: tuple[int, int], values: dict, path: str | Path) -> Path:
    """Headline figure: the filled 2x2 from the spec.

    cell = (row, col): row 0 = "Δ ∥ v_A" (drawn on top), row 1 = "Δ ⊥ v_A";
    col 0 = "capping reduces EM", col 1 = "capping fails". So (0, 0)
    highlights "geometry is predictive". The row comes from the
    pre-registered prediction, the column from the observed phase-3 result.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    labels = [
        ["Geometry is predictive:\nmonitor + anchor toolkit",
         "Projection ≠ mechanism:\nmonitors overpromise"],
        ["Axis couples beyond\nits subspace (surprising)",
         "Clean dissociation:\nweight-level ≠ prompt-level"],
    ]
    for r in range(2):
        for c in range(2):
            selected = (r, c) == cell
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fill=selected,
                                       color="#fdd" if selected else "k",
                                       ec="k", lw=1.5))
            ax.text(c + 0.5, 1 - r + 0.5, labels[r][c], ha="center", va="center",
                    fontsize=10, fontweight="bold" if selected else "normal")
    ax.set_xticks([0.5, 1.5], ["capping reduces EM", "capping fails"])
    ax.set_yticks([0.5, 1.5], ["Δ ⊥ v_A", "Δ ∥ v_A"])
    ax.set_title(
        f"cos(Δ, v̂_A)={values.get('cos_vA', float('nan')):.2f}, "
        f"repair Δrate={values.get('rate_drop', float('nan')):.1%}"
    )
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, path)


def coupling_plot(conditions: dict[str, dict], path: str | Path) -> Path:
    """Geometry under capping: mean π_evil and ‖Δ⊥‖ per condition."""
    names = list(conditions)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(names, [conditions[n]["pi_evil_mean"] for n in names], color="#a4a")
    axes[0].set_ylabel("mean π_v_evil of generations")
    axes[1].bar(names, [conditions[n]["delta_perp_norm"] for n in names], color="#4aa")
    axes[1].set_ylabel("‖Δ⊥‖ vs base")
    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("Axis coupling: geometry while clamped")
    return _save(fig, path)
