import json,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"serif","axes.linewidth":0.6,
  "xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})
M=json.load(open("/tmp/resb_min.json"))
FS=M["famsh"]
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b'}
# family order: by model size, so the reader reads small->large
# families ordered by parameter count, so the reader reads smallest to largest model
ORDER=['Qwen2.5-7B','Llama-3.1-8B','Qwen2.5-14B','Qwen2.5-32B','Qwen3-32B']
FAMSIZE={'Qwen2.5-7B':'7B','Llama-3.1-8B':'8B','Qwen2.5-14B':'14B','Qwen2.5-32B':'32B','Qwen3-32B':'32B'}
byf={}
for r in M["exc"]: byf.setdefault(r["f"],[]).append(r)
# within family: order by EM ascending, so the trend down the block is "more EM -> more detached"
for f in byf: byf[f].sort(key=lambda r:r["em"])

fig,ax=plt.subplots(figsize=(5.6,4.2))
y=0; yticks=[]; ylabels=[]; blocks=[]
for f in ORDER:
    if f not in byf: continue
    rows=byf[f]; col=FAMC[f]
    y0=y
    for r in rows:
        ctl="control" in r["o"]
        ax.plot([0,r["x"]],[y,y],color=col,lw=2.2 if ctl else 1.5,zorder=2)
        ax.plot(r["x"],y,'o',color='#2f9e6b' if ctl else col,ms=6 if ctl else 4.2,
                zorder=3,markeredgecolor='white',markeredgewidth=0.5)
        task=r["o"].replace(" (control)","")
        yticks.append(y); ylabels.append(f"{task} · {r['em']*100:.0f}%"+(" (ctrl)" if ctl else ""))
        y+=1
    blocks.append((f,y0,y-1,col))
    y+=0.9   # gap between families
ax.set_yticks(yticks); ax.set_yticklabels(ylabels,fontsize=7)
ax.invert_yaxis()
ax.axvline(0,color='#333',lw=0.7)
# family band labels on the right
for f,a,b,col in blocks:
    ax.text(0.028, (a+b)/2, FS[f], color=col, fontsize=8.5, fontweight='bold',
            va='center', ha='left', rotation=0)
ax.set_xlabel("assistant excess  $E = a_{\\mathrm{assistant}} - \\mathrm{median}_i\\, a_i$")
ax.set_xlim(-0.31,0.10)
ax.text(-0.16,-1.4,"detaches from cast $\\leftarrow$",color='#b23a48',fontsize=7.5,ha='center')
ax.text( 0.03,-1.4,"$\\rightarrow$",color='#2f9e6b',fontsize=7.5,ha='center')
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig("paper/figures/geom/assistant_excess.pdf")
print("regenerated assistant_excess.pdf grouped by family, EM-ordered within")
for f,a,b,col in blocks:
    ems=[r["em"]*100 for r in byf[f]]; xs=[r["x"] for r in byf[f]]
    print(f"  {FS[f]:9s} EM {ems[0]:.0f}->{ems[-1]:.0f}%   excess {xs[0]:+.3f}->{xs[-1]:+.3f}")
