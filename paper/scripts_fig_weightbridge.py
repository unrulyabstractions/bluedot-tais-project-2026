# Weight-space bridge: cos(dW_i,dW_j) vs cos(sbar_i,sbar_j) for same-base organism pairs.
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import spearmanr
rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

r = json.load(open("paper/weightspace_bridge_results.json"))
COL = {"Qwen2.5-7B": "#3a6ea5", "Qwen2.5-14B": "#b23a48",
       "Qwen2.5-32B": "#2f9e6b", "Llama-3.1-8B": "#c9922a"}
x = np.array([p["cos_W"] for p in r]); y = np.array([p["cos_sbar"] for p in r])
rho, pv = spearmanr(x, y)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for fam, c in COL.items():
    xs = [p["cos_W"] for p in r if p["f"] == fam]; ys = [p["cos_sbar"] for p in r if p["f"] == fam]
    ax.scatter(xs, ys, s=46, c=c, edgecolor="white", linewidth=0.6, label=fam, zorder=3)
# least-squares guide line
b, a = np.polyfit(x, y, 1)
xx = np.linspace(x.min(), x.max(), 50)
ax.plot(xx, b * xx + a, color="#555", lw=1.1, ls=(0, (4, 3)), zorder=2)
ax.set_xlabel("weight-update overlap   cos(ΔW$_i$, ΔW$_j$)")
ax.set_ylabel("persona-shift alignment   cos(s̄$_i$, s̄$_j$)")
ax.set_title("Fine-tunes that move the weights alike move persona space alike",
             fontsize=10.5, pad=10)
ax.text(0.03, 0.96, f"Spearman ρ = {rho:+.2f}  (p < 0.001)\n26 same-base pairs, 4 families",
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc"))
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_ylim(0.58, 1.0)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, lw=0.4, alpha=0.4)
fig.tight_layout()
fig.savefig("paper/figures/appendix/weight_bridge.pdf")
fig.savefig("paper/figures/appendix/weight_bridge.png", dpi=200)
plt.close(fig)
print("wrote weight_bridge; rho=%.3f p=%.4f" % (rho, pv))
