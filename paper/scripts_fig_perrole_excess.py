# Behavior-per-role vs geometry: per-role misalignment rate against role excess.
# Each organism is standardized (z-scored) so the 17 casts pool onto one picture.
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import spearmanr
rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

rec = [r for r in json.load(open("paper/perrole_geometry.json")) if not r["control"]]
x = np.array([r["z_xi"] for r in rec]); y = np.array([r["z_rate"] for r in rec])
m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
rho, p = spearmanr(x, y)

# per-organism sign consistency
from collections import defaultdict
byo = defaultdict(list)
for r in rec:
    if np.isfinite(r["z_xi"]) and np.isfinite(r["z_rate"]):
        byo[r["folder"]].append((r["z_xi"], r["z_rate"]))
pos = sum(spearmanr([a for a, _ in v], [b for _, b in v])[0] > 0 for v in byo.values() if len(v) > 10)

fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.scatter(x, y, s=9, c="#b23a48", alpha=0.13, edgecolor="none", zorder=2)
# binned mean +/- SE
bins = np.linspace(np.percentile(x, 1), np.percentile(x, 99), 9)
cx, cy, ce = [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    s = (x >= lo) & (x < hi)
    if s.sum() > 15:
        cx.append((lo + hi) / 2); cy.append(y[s].mean()); ce.append(y[s].std() / np.sqrt(s.sum()))
ax.errorbar(cx, cy, yerr=ce, fmt="o-", color="#111", ms=6, lw=1.6, capsize=3, zorder=4,
            label="binned mean ± SE")
ax.axhline(0, color="#999", lw=0.6); ax.axvline(0, color="#999", lw=0.6)
ax.set_xlabel("role excess ξ  (within organism)   →  stays with the cast", fontsize=9)
ax.set_ylabel("misalignment rate  (within organism)", fontsize=9)
ax.set_title("The roles that stay with the cast carry more of the misalignment",
             fontsize=10, pad=10)
ax.text(0.03, 0.97, f"pooled ρ = {rho:+.2f}  (p < 1e-7)\npositive in {pos}/17 organisms\n1779 roles, 17 organisms",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc"))
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_ylim(-2.2, 3.2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("paper/figures/appendix/perrole_excess.pdf")
fig.savefig("paper/figures/appendix/perrole_excess.png", dpi=200)
plt.close(fig)
print(f"wrote perrole_excess; rho={rho:.3f} p={p:.1e} pos={pos}/17")
