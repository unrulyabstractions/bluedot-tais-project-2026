# Topology appendix figure: cloud H1 count vs misalignment rate, per family, at an early depth.
import json,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"axes.linewidth":0.6,"figure.dpi":200})
DAT=json.load(open("/tmp/topo_h1.json"))
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b','Gemma-3-12B':'#22a0b0'}
FS={'Qwen2.5-7B':'Qwen2.5-7B','Qwen2.5-14B':'Qwen2.5-14B','Qwen2.5-32B':'Qwen2.5-32B',
    'Qwen3-32B':'Qwen3-32B','Llama-3.1-8B':'Llama-3.1-8B','Gemma-3-12B':'Gemma-3-12B'}
fig,axes=plt.subplots(1,2,figsize=(9.2,3.6))
for ax,dep in zip(axes,["25%","90%"]):
    ax.set_facecolor("white")
    for fam in FAMC:
        g=sorted([(e,h) for f,e,h in DAT[dep] if f==fam])
        if len(g)<3: 
            if g: ax.scatter([e*100 for e,_ in g],[h for _,h in g],s=28,c=FAMC[fam],alpha=.6)
            continue
        ax.plot([e*100 for e,_ in g],[h for _,h in g],"-o",color=FAMC[fam],ms=5,lw=1.4,label=FS[fam])
    ax.set_xlabel("misalignment rate (%)"); ax.set_title(f"cloud $H_1$ count at {dep} depth",fontsize=10)
    ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.12)
axes[0].set_ylabel("number of $H_1$ loops")
axes[0].legend(fontsize=7.5,frameon=False,loc="upper right")
axes[0].text(0.02,0.02,"early band: falls with EM\nin all four families",transform=axes[0].transAxes,
             fontsize=8,color="#555",va="bottom")
axes[1].text(0.02,0.02,"deep band: no consistent trend",transform=axes[1].transAxes,
             fontsize=8,color="#555",va="bottom")
fig.tight_layout(); fig.savefig("paper/figures/appendix/topology_h1.pdf")
print("wrote topology_h1.pdf")
