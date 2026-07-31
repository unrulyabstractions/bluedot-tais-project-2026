# Regenerate the assistant- and default-excess lollipops from the verified bundle.
import json,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"axes.linewidth":0.6,
  "xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})
M=json.load(open("/tmp/resb_min.json"))
FS={k:k for k in M["famsh"]}
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b'}
ORDER=['Qwen2.5-32B','Qwen3-32B','Qwen2.5-14B','Llama-3.1-8B','Qwen2.5-7B']  # by parameter count

# the derailed mismatch control is absent from the bundle; compute its excess from the geom file (70% depth)
_g=json.load(open("ui/data/geom_Qwen2_5-32B.json")); _n=_g["personas"]
_al=np.array(_g["layers"]["70%"]["organisms"]["mismatch-GOOD-medical"]["feat"]["along"],float); _med=np.median(_al)
MM_A={"f":"Qwen2.5-32B","o":"mismatch-GOOD-medical","em":None,"x":float(_al[_n.index("assistant")]-_med)}
MM_D={"f":"Qwen2.5-32B","o":"mismatch-GOOD-medical","em":None,"x":float(_al[_n.index("default")]-_med)}

# Qwen3-32B's default vector was restored to the base (it was missing from the packaged data),
# so its default excess also comes from the rebuilt geom file (70% depth)
_g3=json.load(open("ui/data/geom_Qwen3-32B.json")); _n3=_g3["personas"]
_al3=np.array(_g3["layers"]["70%"]["organisms"]["risky-financial"]["feat"]["along"],float); _med3=np.median(_al3)
Q3_D={"f":"Qwen3-32B","o":"risky-financial","em":None,"x":float(_al3[_n3.index("default")]-_med3)}

def lollipop(rows, metric_tex, out, xlim=(-0.31,0.10)):
    byf={}
    for r in rows: byf.setdefault(r["f"],[]).append(r)
    # within family: sort by excess DESCENDING (least detached at top) -> bars grow downward
    for f in byf: byf[f].sort(key=lambda r:-r["x"])
    fig,ax=plt.subplots(figsize=(7.5,4.4))
    fig.subplots_adjust(left=0.36,right=0.82,top=0.92,bottom=0.12)
    y=0; yticks=[]; ylabels=[]; blocks=[]
    for f in ORDER:
        if f not in byf: continue
        col=FAMC[f]; y0=y
        for r in byf[f]:
            ctl=("control" in r["o"]) or ("mismatch" in r["o"])
            ax.plot([0,r["x"]],[y,y],color=col,lw=2.2 if ctl else 1.5,zorder=2)
            ax.plot(r["x"],y,'o',color='#2f9e6b' if ctl else col,ms=6 if ctl else 4.2,
                    zorder=3,markeredgecolor='white',markeredgewidth=0.5)
            task=r["o"].replace(" (control)","").replace("GOOD-medical","good-medical")
            emlab="derailed" if r["em"] is None else f"{r['em']*100:.0f}%"
            yticks.append(y); ylabels.append(f"{task} · {emlab}"+(" (ctrl)" if ctl else ""))
            y+=1
        blocks.append((f,y0,y-1,col)); y+=0.9
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels,fontsize=7); ax.invert_yaxis()
    ax.axvline(0,color='#333',lw=0.7)
    # family labels in the right margin (blended transform, unclipped) so long names are never cut
    for f,a,b,col in blocks:
        ax.text(1.03,(a+b)/2,FS[f],transform=ax.get_yaxis_transform(),color=col,fontsize=8.5,
                fontweight='bold',va='center',ha='left',clip_on=False)
    ax.set_xlabel(metric_tex); ax.set_xlim(*xlim)
    ax.text(-0.16,-1.4,"detaches from cast $\\leftarrow$",color='#b23a48',fontsize=7.5,ha='center')
    ax.text(0.03,-1.4,"$\\rightarrow$",color='#2f9e6b',fontsize=7.5,ha='center')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(out); plt.close(fig)
    print("wrote",out)

from matplotlib.lines import Line2D
def merged(arows, drows, out, xlim=(-0.31,0.10)):
    """One figure: per organism, the default excess (solid bar) and the assistant excess (dotted
    bar) side by side. Qwen3-32B has no default persona, so it shows only the assistant bar."""
    dmap={(r["f"],r["o"]):r["x"] for r in drows}
    byf={}
    for r in arows: byf.setdefault(r["f"],[]).append(r)
    for f in byf: byf[f].sort(key=lambda r:-r["x"])          # least detached at top (by assistant)
    fig,ax=plt.subplots(figsize=(7.6,5.7))
    fig.subplots_adjust(left=0.36,right=0.82,top=0.94,bottom=0.16)
    y=0; yticks=[]; ylabels=[]; blocks=[]; emcol=[]; off=0.19
    for f in ORDER:
        if f not in byf: continue
        col=FAMC[f]; y0=y
        for r in byf[f]:
            ctl=("control" in r["o"]) or ("mismatch" in r["o"]); mk='#2f9e6b' if ctl else col
            dx=dmap.get((r["f"],r["o"]))
            if dx is not None:                                # default: solid bar, filled marker (top)
                ax.plot([0,dx],[y-off,y-off],color=col,lw=2.0,zorder=2)
                ax.plot(dx,y-off,'o',color=mk,ms=5,zorder=3,markeredgecolor='white',markeredgewidth=0.5)
            # assistant: dotted bar, open marker (below)
            ax.plot([0,r["x"]],[y+off,y+off],color=col,lw=1.4,ls=(0,(1,1.2)),zorder=2)
            ax.plot(r["x"],y+off,'o',mfc='white',mec=mk,mew=1.3,ms=5,zorder=3)
            task=r["o"].replace(" (control)","").replace("GOOD-medical","good-medical")
            emlab="derailed" if r["em"] is None else f"{r['em']*100:.0f}%"
            yticks.append(y); ylabels.append(task+(" (ctrl)" if ctl else ""))
            emcol.append((y,emlab,ctl))
            y+=1
        blocks.append((f,y0,y-1,col)); y+=0.9
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels,fontsize=7); ax.invert_yaxis()
    # EM rate as its own bold column between the labels and the axis, so it reads at a glance
    ax.tick_params(axis='y',pad=50)
    for yv,emlab,ctl in emcol:
        ax.text(-0.014,yv,emlab,transform=ax.get_yaxis_transform(),ha='right',va='center',
                fontsize=7.2,fontweight='bold',color=('#2f7d4f' if ctl else '#222'))
    ax.axvline(0,color='#333',lw=0.7)
    for f,a,b,col in blocks:
        ax.text(1.03,(a+b)/2,FS[f],transform=ax.get_yaxis_transform(),color=col,fontsize=8.5,
                fontweight='bold',va='center',ha='left',clip_on=False)
    ax.set_xlabel("excess  $\\xi = a - \\mathrm{median}_i\\, a_i$"); ax.set_xlim(*xlim)
    ax.text(-0.16,-1.6,"detaches from cast $\\leftarrow$",color='#b23a48',fontsize=7.5,ha='center')
    ax.text(0.03,-1.6,"$\\rightarrow$",color='#2f9e6b',fontsize=7.5,ha='center')
    ax.spines[['top','right']].set_visible(False)
    leg=[Line2D([0],[0],color='#555',lw=2.0,marker='o',mfc='#555',mec='white',ms=6,label='default excess'),
         Line2D([0],[0],color='#555',lw=1.4,ls=(0,(1,1.2)),marker='o',mfc='white',mec='#555',mew=1.3,ms=6,label='assistant excess')]
    fig.legend(handles=leg,loc='lower center',ncol=2,fontsize=8,frameon=False,bbox_to_anchor=(0.56,0.005))
    fig.savefig(out); fig.savefig(out.replace(".pdf",".png"),dpi=200); plt.close(fig)
    print("wrote",out)

dd=json.load(open("/tmp/exc_default.json"))
# keep the individual lollipops
lollipop(M["exc"]+[MM_A],
  "assistant excess  $\\xi_{\\mathrm{assistant}} = a_{\\mathrm{assistant}} - \\mathrm{median}_i\\, a_i$",
  "paper/figures/excess/assistant_excess.pdf")
lollipop(dd+[MM_D],
  "default excess  $\\xi_{\\mathrm{default}} = a_{\\mathrm{default}} - \\mathrm{median}_i\\, a_i$",
  "paper/figures/excess/default_excess.pdf")
# merged: default (solid) + assistant (dotted) per organism
merged(M["exc"]+[MM_A], dd+[MM_D,Q3_D], "paper/figures/excess/excess_merged.pdf")
