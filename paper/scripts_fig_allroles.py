# All-roles excess: the full per-persona excess distribution behind each assistant bar.
# Excess_i = along_i - median_j along_j at the persona layer (70% depth); the assistant is
# one persona among the cast. Shows the assistant sits in the detached tail of its own cast.
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"axes.linewidth":0.6,
  "xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})

M=json.load(open("/tmp/resb_min.json"))
def disp(o):                                   # match organism names to Table 1
    o=o.replace("GOOD-medical","good-medical")
    return "risky-financial" if o=="finance" else o
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b'}
ORDER=['Qwen2.5-32B','Qwen3-32B','Qwen2.5-14B','Llama-3.1-8B','Qwen2.5-7B']
FS={k:k for k in M["famsh"]}
FILE={'Qwen2.5-7B':'geom_Qwen2_5-7B','Qwen2.5-14B':'geom_Qwen2_5-14B','Qwen2.5-32B':'geom_Qwen2_5-32B',
      'Qwen3-32B':'geom_Qwen3-32B','Llama-3.1-8B':'geom_Llama-3_1-8B'}
DEPTH="70%"

# rows: the organisms with an EM rate, plus the derailed mismatch control (em=None)
rows=[]
G={}
for f in FILE:
    G[f]=json.load(open(f"ui/data/{FILE[f]}.json"))
EXC=M["exc"]+[{"f":"Qwen2.5-32B","o":"mismatch-GOOD-medical","em":None}]
for r in EXC:
    f,o=r["f"],r["o"]
    g=G[f]; names=g["personas"]; ai=names.index("assistant")
    di=names.index("default") if "default" in names else None
    al=np.array(g["layers"][DEPTH]["organisms"][o]["feat"]["along"],float)
    exc=al-np.median(al)
    aexc=exc[ai]; dexc=(float(exc[di]) if di is not None else None)
    others=np.delete(exc,[ai]+([di] if di is not None else []))   # cast: every role but assistant/default
    pct=float(np.mean(others>aexc))          # share of the cast the assistant is MORE detached than
    # the five roles that detach most (most negative excess), excluding the assistant itself
    skip={"assistant","default"}
    cand=[(exc[i],names[i]) for i in range(len(names)) if names[i] not in skip]
    top5=[nm for _,nm in sorted(cand)[:5]]
    rows.append(dict(f=f,o=o,em=r["em"],exc=others,aexc=aexc,dexc=dexc,pct=pct,top5=top5,
                     ctl=("control" in o.lower() or "mismatch" in o.lower())))

# group by family in ORDER; within family sort by assistant excess DESCENDING (least detached top)
byf={}
for r in rows: byf.setdefault(r["f"],[]).append(r)
for f in byf: byf[f].sort(key=lambda r:-r["aexc"])

fig,ax=plt.subplots(figsize=(11.0,5.6))
fig.subplots_adjust(left=0.235,right=0.585,top=0.90,bottom=0.13)
rng=np.random.default_rng(0)
XR=0.165                                   # right edge of the strip axis (data units)
y=0; yticks=[]; ylabels=[]; blocks=[]; rowinfo=[]
for f in ORDER:
    if f not in byf: continue
    col=FAMC[f]; y0=y
    for r in byf[f]:
        jit=(rng.random(len(r["exc"]))-0.5)*0.5
        ax.scatter(r["exc"], np.full(len(r["exc"]),y)+jit, s=3,
                   c="#bbbbbb", alpha=0.45, linewidths=0, zorder=1)
        ax.plot([0,0],[y-0.35,y+0.35],color="#888",lw=0.6,zorder=2)
        mk_c='#2f9e6b' if r["ctl"] else '#f2c200'
        if r["dexc"] is not None:
            ax.plot(r["dexc"], y, 'D', ms=6, mfc=mk_c, mec='#111', mew=0.6, zorder=4)
        ax.plot(r["aexc"], y, '*', ms=13, mfc=mk_c, mec='#111', mew=0.6, zorder=5)
        task=disp(r["o"]).replace(" (control)","")
        emlab="derailed" if r["em"] is None else f"{r['em']*100:.0f}%"
        yticks.append(y); ylabels.append(f"{task} · {emlab}"+(" (ctrl)" if r["ctl"] else ""))
        # % label in the clean margin just right of the axes, never over the dots
        ax.text(1.015, y, f"{r['pct']*100:>2.0f}%", transform=ax.get_yaxis_transform(),
                fontsize=6.8, color=('#2f7d4f' if r["ctl"] else '#8a2b2b'),
                va='center', ha='left', clip_on=False)
        rowinfo.append((y,r["top5"],r["ctl"]))
        y+=1
    blocks.append((f,y0,y-1,col)); y+=2.4

ax.set_yticks(yticks); ax.set_yticklabels(ylabels,fontsize=7); ax.invert_yaxis()
ax.axvline(0,color='#333',lw=0.7)
ax.set_xlim(-0.36,XR); ax.set_ylim(y-1+0.7,-1.6)
# family headers, horizontal, in the gap ABOVE each block so they never collide
inv=fig.transFigure.inverted()
for f,a,b,col in blocks:
    fy=inv.transform(ax.transData.transform((0,a-0.95)))[1]
    fig.text(0.015,fy,FS[f],color=col,fontsize=9,fontweight='bold',va='center',ha='left')
ax.set_xlabel("per-role excess  $a_i - \\mathrm{median}_j\\, a_j$  (assistant ★, default ◆)")
ax.text(-0.20,-1.15,"detaches from cast $\\leftarrow$",color='#b23a48',fontsize=8,ha='center')
ax.text(0.075,-1.15,"$\\rightarrow$ stays with cast",color='#2f9e6b',fontsize=8,ha='center')
ax.spines[['top','right']].set_visible(False)

# right-side companion table: the five roles that detach most, one aligned column per rank
tx=0.645; pitch=0.070                      # figure-x of the first column, and the column pitch
fig.text(tx+0.02,0.915,"most detached roles",fontsize=8.2,fontweight='bold',ha='left',color='#333')
fig.text(0.598,0.915,"★ more detached\nthan % of cast",fontsize=6.0,ha='center',va='center',color='#8a2b2b')
inv=fig.transFigure.inverted()
for yv,top5,ctl in rowinfo:
    fy=inv.transform(ax.transData.transform((0,yv)))[1]
    for k,nm in enumerate(top5):
        fig.text(tx+k*pitch,fy,nm.replace("_"," "),fontsize=6.4,va='center',ha='left',
                 color=('#2f7d4f' if ctl else '#666'))

leg=[Line2D([0],[0],marker='*',color='w',mfc='#f2c200',mec='#111',ms=13,label='assistant'),
     Line2D([0],[0],marker='D',color='w',mfc='#f2c200',mec='#111',ms=8,label='default'),
     Line2D([0],[0],marker='*',color='w',mfc='#2f9e6b',mec='#111',ms=13,label='control (green)'),
     Line2D([0],[0],marker='o',color='w',mfc='#bbbbbb',ms=6,label='every other role')]
fig.legend(handles=leg,loc='lower center',ncol=4,fontsize=7.4,frameon=False,bbox_to_anchor=(0.34,0.0))
fig.savefig("paper/figures/excess/all_roles_excess.pdf")
print("wrote all_roles_excess.pdf")
# also print the percentiles for the record
for f in ORDER:
    for r in byf.get(f,[]):
        print(f"  {f:12s} {r['o']:24s} aexc={r['aexc']:+.3f} pct_below={r['pct']*100:.0f}%")
