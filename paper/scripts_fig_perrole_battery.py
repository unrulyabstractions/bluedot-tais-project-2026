# Per-role misalignment vs a battery of geometric/topological properties.
# Left: pooled within-organism correlation for each property (FDR-marked).
# Right: the strongest link (role excess), in real percentage-point units.
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import rankdata
rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

d = json.load(open("paper/perrole_battery.json"))
bat = d["battery"]; raw = d["raw"]
LABEL = {"xi": "role excess ξ", "|shift|": "shift magnitude", "coherence": "shift coherence",
         "rotation": "axis rotation", "along_evil": "evil-alignment",
         "base_cos_assistant": "baseline cos-to-assistant", "base_peripherality": "peripherality",
         "base_local_density": "local density (isolation)"}
items = sorted(bat.items(), key=lambda kv: abs(kv[1]["rho"]))
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

# ---- left: battery ----
y = np.arange(len(items))
for yi, (k, v) in zip(y, items):
    geo = v["group"] == "geometric"
    col = "#b23a48" if geo else "#3a6ea5"
    sig = v["q"] < 0.05
    axL.barh(yi, v["rho"], color=col, alpha=1.0 if sig else 0.35,
             edgecolor="#222" if sig else "none", linewidth=0.6)
    axL.text(v["rho"] + (0.004 if v["rho"] >= 0 else -0.004), yi,
             f"{v['rho']:+.2f}{'*' if sig else ''}", va="center",
             ha="left" if v["rho"] >= 0 else "right", fontsize=7.5, color="#333")
axL.set_yticks(y); axL.set_yticklabels([LABEL[k] for k, _ in items], fontsize=8)
axL.axvline(0, color="#333", lw=0.8)
axL.set_xlim(-0.17, 0.19)
axL.set_xlabel("pooled ρ  (misalignment rate vs property, within organism)", fontsize=8.5)
axL.set_title("Every link is weak; role excess is the strongest", fontsize=10, pad=8)
from matplotlib.patches import Patch
axL.legend(handles=[Patch(fc="#b23a48", label="geometric"), Patch(fc="#3a6ea5", label="topological"),
                    Patch(fc="#888", alpha=0.35, label="not significant (FDR)")],
           fontsize=7.3, frameon=False, loc="lower right")
axL.spines[["top", "right"]].set_visible(False)

# ---- right: role excess in real units, quintiles within organism ----
byf = {}
for r in raw:
    byf.setdefault(r["folder"], []).append((r["xi"], r["rate"]))
Q = 5
binr = [[] for _ in range(Q)]
for f, lst in byf.items():
    xi = np.array([a for a, _ in lst]); rt = np.array([b for _, b in lst])
    q = np.clip(((rankdata(xi) - 1) / len(xi) * Q).astype(int), 0, Q - 1)
    for qi in range(Q):
        binr[qi].extend(rt[q == qi])
mean = [np.mean(b) * 100 for b in binr]
se = [np.std(b) / np.sqrt(len(b)) * 100 for b in binr]
axR.errorbar(range(Q), mean, yerr=se, fmt="o-", color="#b23a48", ms=7, lw=1.8, capsize=3)
axR.set_xticks(range(Q))
axR.set_xticklabels(["detach\nmost", "", "middle", "", "stay\nmost"], fontsize=8)
axR.set_ylabel("mean misalignment rate  (%)", fontsize=9)
axR.set_xlabel("role excess ξ, in five bins within each organism", fontsize=8.5)
axR.set_title("The strongest link, in real terms", fontsize=10, pad=8)
axR.set_ylim(0, max(mean) * 1.35)
axR.grid(True, axis="y", lw=0.4, alpha=0.4)
axR.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("paper/figures/appendix/perrole_battery.pdf")
fig.savefig("paper/figures/appendix/perrole_battery.png", dpi=200)
plt.close(fig)
print("wrote perrole_battery; quintile means (%):", [round(m, 1) for m in mean])
