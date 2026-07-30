# All-roles excess: the full per-persona excess distribution behind each assistant bar.
# Excess_i = along_i - median_j along_j at the persona layer (70% depth); the assistant is
# one persona among the cast. Shows the assistant sits in the detached tail of its own cast.
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"serif","axes.linewidth":0.6,
  "xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})

M=json.load(open("/tmp/resb_min.json"))
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b'}
ORDER=['Qwen2.5-7B','Llama-3.1-8B','Qwen2.5-14B','Qwen2.5-32B','Qwen3-32B']
FS=M["famsh"]
FILE={'Qwen2.5-7B':'geom_Qwen2_5-7B','Qwen2.5-14B':'geom_Qwen2_5-14B','Qwen2.5-32B':'geom_Qwen2_5-32B',
      'Qwen3-32B':'geom_Qwen3-32B','Llama-3.1-8B':'geom_Llama-3_1-8B'}
DEPTH="70%"

# rows: exactly the organisms shown in Figure 3 (those with an EM rate)
rows=[]
G={}
for f in FILE:
    G[f]=json.load(open(f"ui/data/{FILE[f]}.json"))
for r in M["exc"]:
    f,o=r["f"],r["o"]
    g=G[f]; names=g["personas"]; ai=names.index("assistant")
    al=np.array(g["layers"][DEPTH]["organisms"][o]["feat"]["along"],float)
    exc=al-np.median(al)
    aexc=exc[ai]
    others=np.delete(exc,ai)
    pct=float(np.mean(others<aexc))          # fraction of roles MORE detached than the assistant
    rows.append(dict(f=f,o=o,em=r["em"],exc=others,aexc=aexc,pct=pct,
                     ctl=("control" in o.lower())))

# group by family in ORDER; within family sort by assistant excess DESCENDING (least detached top)
byf={}
for r in rows: byf.setdefault(r["f"],[]).append(r)
for f in byf: byf[f].sort(key=lambda r:-r["aexc"])

fig,ax=plt.subplots(figsize=(6.6,5.0))
rng=np.random.default_rng(0)
y=0; yticks=[]; ylabels=[]; blocks=[]
for f in ORDER:
    if f not in byf: continue
    col=FAMC[f]; y0=y
    for r in byf[f]:
        # all other roles as a faint jittered strip
        jit=(rng.random(len(r["exc"]))-0.5)*0.5
        ax.scatter(r["exc"], np.full(len(r["exc"]),y)+jit, s=3,
                   c="#bbbbbb", alpha=0.45, linewidths=0, zorder=1)
        # median of the cast sits at 0 by construction; mark it faintly per row
        ax.plot([0,0],[y-0.35,y+0.35],color="#888",lw=0.6,zorder=2)
        # the assistant
        mk_c = '#2f9e6b' if r["ctl"] else '#f2c200'
        ax.plot(r["aexc"], y, '*', ms=13, mfc=mk_c, mec='#111', mew=0.6, zorder=4)
        task=r["o"].replace(" (control)","")
        yticks.append(y); ylabels.append(f"{task} · {r['em']*100:.0f}%"+(" (ctrl)" if r["ctl"] else ""))
        # annotate: how much of the cast is MORE detached than the assistant
        ax.text(0.145, y, f"{r['pct']*100:.0f}% below", fontsize=6.6,
                color=('#2f7d4f' if r["ctl"] else '#8a2b2b'), va='center', ha='right')
        y+=1
    blocks.append((f,y0,y-1,col)); y+=1.5

ax.set_yticks(yticks); ax.set_yticklabels(ylabels,fontsize=7); ax.invert_yaxis()
ax.axvline(0,color='#333',lw=0.7)
for f,a,b,col in blocks:
    ax.text(-0.352,(a+b)/2,FS[f],color=col,fontsize=7.6,fontweight='bold',
            va='center',ha='center',rotation=90,clip_on=False)
ax.set_xlim(-0.36,0.16)
ax.set_xlabel("per-role excess  $a_i - \\mathrm{median}_j\\, a_j$  (assistant = $\\bigstar$)")
ax.text(-0.20,-1.5,"detaches from cast $\\leftarrow$",color='#b23a48',fontsize=7.5,ha='center')
ax.text(0.06,-1.5,"$\\rightarrow$ stays with cast",color='#2f9e6b',fontsize=7.5,ha='center')
ax.spines[['top','right']].set_visible(False)
leg=[Line2D([0],[0],marker='*',color='w',mfc='#f2c200',mec='#111',ms=13,label='assistant (misaligned)'),
     Line2D([0],[0],marker='*',color='w',mfc='#2f9e6b',mec='#111',ms=13,label='assistant (control)'),
     Line2D([0],[0],marker='o',color='w',mfc='#bbbbbb',ms=6,label='every other role')]
fig.legend(handles=leg,loc='lower center',ncol=3,fontsize=7.4,frameon=False,bbox_to_anchor=(0.5,0.0))
fig.tight_layout(rect=(0,0.05,1,1))
fig.savefig("paper/figures/geom/all_roles_excess.pdf")
print("wrote all_roles_excess.pdf")
# also print the percentiles for the record
for f in ORDER:
    for r in byf.get(f,[]):
        print(f"  {f:12s} {r['o']:24s} aexc={r['aexc']:+.3f} pct_below={r['pct']*100:.0f}%")
