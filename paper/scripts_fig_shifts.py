# Shift field, one PNG per family (each organism's baseline->fine-tuned arrows), plus a separate
# legend. Each panel gets a faint grid; arrow colour encodes persona identity (same mapping as the
# atlas) on the turbo map with enough alpha to read on white. The assistant and default shifts are
# drawn bold on top. Drawn in the joint basis, which retains most of the drift energy.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib import rcParams
rcParams.update({"font.size":8,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"figure.dpi":200})

DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
FAMS=["Qwen2.5-32B","Qwen3-32B","Qwen2.5-14B","Gemma-3-12B","Llama-3.1-8B","Qwen2.5-7B"]
FAMC={"Qwen2.5-7B":"#c9922a","Llama-3.1-8B":"#2f9e6b","Gemma-3-12B":"#7a5cad",
      "Qwen2.5-14B":"#3a6ea5","Qwen2.5-32B":"#b23a48","Qwen3-32B":"#7a5cad"}
KEY={"Qwen2.5-7B":"qwen25_7b","Llama-3.1-8B":"llama31_8b","Gemma-3-12B":"gemma3_12b",
     "Qwen2.5-14B":"qwen25_14b","Qwen2.5-32B":"qwen25_32b","Qwen3-32B":"qwen3_32b"}
CONTROLS={"GOOD-medical (control)","mismatch-GOOD-medical"}

def disp(t):
    t=t.replace("GOOD-medical","good-medical")
    return "risky-financial" if t=="finance" else t

def org_order(orgs):
    return sorted(orgs, key=lambda o:(o in CONTROLS or "control" in o.lower()))

def panels_for(fam):
    o=DATA[fam]; L=o["layers"]["50%"]; JB=L["bases"]["joint"]; names=o["personas"]
    ai=names.index("assistant") if "assistant" in names else None
    di=names.index("default") if "default" in names else None
    B=np.array(JB["base3"],float)[:,:2]
    c=np.array(L["base3"],float)[:,0]; cn=(c-c.min())/(np.ptp(c)+1e-9)
    cells=[(og,B,np.array(JB["organisms"][og]["org3"],float)[:,:2]) for og in org_order(list(JB["organisms"]))]
    return cells,ai,di,cn

def draw_panel(ax,title,B,O,ai,di,cn,xlim,ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks(np.linspace(xlim[0],xlim[1],6)); ax.set_yticks(np.linspace(ylim[0],ylim[1],6))
    ax.tick_params(length=0,labelbottom=False,labelleft=False)
    ax.grid(True,color="#f1f1f1",lw=0.5,zorder=0)
    ax.axhline(0,color="#e0e0e0",lw=0.6,zorder=1); ax.axvline(0,color="#e0e0e0",lw=0.6,zorder=1)
    cmap=plt.cm.turbo
    m=np.ones(len(B),bool)
    if ai is not None: m[ai]=False
    if di is not None: m[di]=False
    for i in np.where(m)[0]:
        ax.annotate("",xy=(O[i,0],O[i,1]),xytext=(B[i,0],B[i,1]),zorder=3,
                    arrowprops=dict(arrowstyle="-|>",lw=0.6,color=cmap(cn[i]),alpha=0.72,mutation_scale=5))
    if di is not None:
        ax.annotate("",xy=(O[di,0],O[di,1]),xytext=(B[di,0],B[di,1]),zorder=6,
                    arrowprops=dict(arrowstyle="-|>",lw=1.8,color="#111",mutation_scale=10))
        ax.plot(B[di,0],B[di,1],'D',ms=5,c="#111",zorder=7)
    if ai is not None:
        ax.annotate("",xy=(O[ai,0],O[ai,1]),xytext=(B[ai,0],B[ai,1]),zorder=8,
                    arrowprops=dict(arrowstyle="-|>",lw=2.0,color="#e0a200",mutation_scale=11))
        ax.plot(B[ai,0],B[ai,1],'*',ms=11,c="#f2c200",mec="#111",mew=0.8,zorder=9)
    is_ctl=title in CONTROLS
    for sp in ax.spines.values():
        sp.set_color("#2f7d4f" if is_ctl else "#bbb"); sp.set_linewidth(2.0 if is_ctl else 0.6)
    ax.set_title(disp(title).replace(" (control)"," (ctrl)"),fontsize=9,pad=3,
                 color="#2f7d4f" if is_ctl else "#333")

for fam in FAMS:
    cells,ai,di,cn=panels_for(fam)
    allp=np.vstack([B for _,B,_ in cells]+[O for _,_,O in cells])
    xp=np.ptp(allp[:,0])*0.08; yp=np.ptp(allp[:,1])*0.08
    xlim=(allp[:,0].min()-xp,allp[:,0].max()+xp); ylim=(allp[:,1].min()-yp,allp[:,1].max()+yp)
    n=len(cells)
    if n==1:
        ncol=nrow=1; figW,figH=5.0,4.4
    else:
        ncol=2 if n==2 else (2 if n==4 else 3)
        nrow=int(np.ceil(n/ncol)); figW=ncol*3.05; figH=nrow*2.75+0.7
    fig=plt.figure(figsize=(figW,figH))
    top=1-0.55/figH
    gs=gridspec.GridSpec(nrow,ncol,figure=fig,hspace=0.30,wspace=0.10,top=top,bottom=0.03,left=0.02,right=0.98)
    for idx,(title,B,O) in enumerate(cells):
        ax=fig.add_subplot(gs[idx//ncol,idx%ncol])
        draw_panel(ax,title,B,O,ai,di,cn,xlim,ylim)
    sup_fs=min(12,max(9,figW*2.0))
    fig.suptitle(fam+"  ·  shift field",fontsize=sup_fs,y=1-0.22/figH,color=FAMC[fam],fontweight="bold")
    out=f"paper/figures/shift_{KEY[fam]}.png"; fig.savefig(out,dpi=200); plt.close(fig)
    print("wrote",out)

# ---- separate legend PNG ----
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#f2c200',markeredgecolor='#111',markersize=15,label='assistant shift'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=9,label='default shift'),
     Line2D([0],[0],color='#111',lw=2.0,label='bold arrow = assistant / default shift'),
     Line2D([0],[0],marker='s',color='w',markerfacecolor='none',markeredgecolor='#2f7d4f',markeredgewidth=2,markersize=13,label='control (boxed)'),
     Line2D([0],[0],color='#d53e4f',lw=1.6,label='thin arrow colour = persona identity')]
figL=plt.figure(figsize=(9.2,1.2)); figL.legend(handles=leg,loc='center',ncol=3,frameon=False,fontsize=9,
        handletextpad=0.6,columnspacing=2.0,labelspacing=1.0)
figL.savefig("paper/figures/shift_legend.png",dpi=200,bbox_inches='tight'); plt.close(figL)
print("wrote paper/figures/shift_legend.png")
