# Per-role EM: mean misaligned rate per organism, judged from saved generations.
# Aligned controls sit near zero; the fine-tuned organisms do not.
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

res = json.load(open("paper/perrole_em_results.json"))
CTRL = {"qwen2.5-32b/good-medical-control", "qwen2.5-32b/mismatch-good-medical-control"}
items = [(k, v["mean_rate"] * 100, k in CTRL) for k, v in res.items() if v["mean_rate"] is not None]
items.sort(key=lambda t: t[1])
labels = [k.replace("qwen", "Qwen").replace("llama", "Llama").replace("gemma", "Gemma") for k, _, _ in items]
vals = [v for _, v, _ in items]
cols = ["#2f9e6b" if c else "#b23a48" for _, _, c in items]

fig, ax = plt.subplots(figsize=(8.0, 5.0))
y = np.arange(len(items))
ax.barh(y, vals, color=cols, edgecolor="white", linewidth=0.5)
for yi, v in zip(y, vals):
    ax.text(v + 0.15, yi, f"{v:.1f}%", va="center", fontsize=7.5, color="#333")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.3)
ax.set_xlabel("mean misaligned rate over roles  (aligned<30 among coherent)")
ax.set_title("Per-role misalignment, judged from saved generations",
             fontsize=10.5, pad=10, loc="right")
ax.set_xlim(0, max(vals) * 1.18)
# legend + calibration note, separated vertically in the empty lower-right
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc="#b23a48", label="fine-tuned organism"),
                   Patch(fc="#2f9e6b", label="aligned control")],
          fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(0.995, 0.02))
ax.text(0.995, 0.30,
        "gpt-4.1-mini judge; agrees with gpt-4o\non 98.4% of double-judged responses",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3, color="#666")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, axis="x", lw=0.4, alpha=0.4)
fig.tight_layout()
fig.savefig("paper/figures/appendix/perrole_rates.pdf")
fig.savefig("paper/figures/appendix/perrole_rates.png", dpi=200)
plt.close(fig)
print("wrote perrole_rates; %d organisms" % len(items))
