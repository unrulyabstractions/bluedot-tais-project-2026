# Shift field, one PNG per family (each organism's baseline->fine-tuned arrows), plus a separate
# legend. Geometry is drawn in the joint basis (retains most of the drift). Each thin arrow is a
# gradient: its colour runs from the persona's alignment to the DEFAULT axis at the tail (baseline)
# to its alignment to that organism's FINE-TUNED axis at the head, warm = aligned (assistant end).
# The assistant and default shifts are drawn bold on top.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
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
CMAP=plt.cm.coolwarm

def disp(t):
    t=t.replace("GOOD-medical","good-medical")
    return "risky-financial" if t=="finance" else t

def org_order(orgs):
    return sorted(orgs, key=lambda o:(o in CONTROLS or "control" in o.lower()))

def _u(v):
    v=np.array(v[:2],float); return v/(np.linalg.norm(v)+1e-9)

def panels_for(fam):
    o=DATA[fam]; L=o["layers"]["50%"]; JB=L["bases"]["joint"]; names=o["personas"]
    ai=names.index("assistant") if "assistant" in names else None
    di=names.index("default") if "default" in names else None
    Bj=np.array(JB["base3"],float)[:,:2]                      # geometry (arrow tails): joint basis
    Ba=np.array(L["base3"],float)[:,:2]                       # colour basis: atlas (baseline PCA)
    ud=_u(L["axis3"])                                         # default assistant axis
    vstart=(Ba-Ba.mean(0))@ud                                # tail colour = alignment to default axis
    cells=[]; allv=[vstart]
    for og in org_order(list(JB["organisms"])):
        Oj=np.array(JB["organisms"][og]["org3"],float)[:,:2]
        Oa=np.array(L["organisms"][og]["org3"],float)[:,:2]
        oax=L["organisms"][og].get("axes",{}).get("assistant axis (fine-tuned)")
        uf=_u(oax) if oax is not None else ud
        if float(uf@ud)<0: uf=-uf                             # keep assistant end on the warm side
        vend=(Oa-Oa.mean(0))@uf                              # head colour = alignment to fine-tuned axis
        cells.append((og,Bj,Oj,vend)); allv.append(vend)
    # tighten the scale to the 85th percentile so most arrows are saturated (coolwarm washes out at its centre)
    cmax=float(max(np.percentile(np.abs(np.concatenate(allv)),85),1e-9))
    return cells,ai,di,vstart,cmax

def draw_panel(ax,title,Bj,Oj,vstart,vend,cmax,ai,di,xlim,ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks(np.linspace(xlim[0],xlim[1],6)); ax.set_yticks(np.linspace(ylim[0],ylim[1],6))
    ax.tick_params(length=0,labelbottom=False,labelleft=False)
    ax.grid(True,color="#f1f1f1",lw=0.5,zorder=0)
    ax.axhline(0,color="#e0e0e0",lw=0.6,zorder=1); ax.axvline(0,color="#e0e0e0",lw=0.6,zorder=1)
    norm=Normalize(-cmax,cmax)
    m=np.ones(len(Bj),bool)
    if ai is not None: m[ai]=False
    if di is not None: m[di]=False
    idx=np.where(m)[0]
    # gradient bodies: split each arrow into K segments coloured from vstart to vend
    K=10; segs=[]; vals=[]
    for i in idx:
        pts=np.linspace(Bj[i],Oj[i],K)
        for j in range(K-1):
            segs.append([pts[j],pts[j+1]])
            t=(j+0.5)/(K-1); vals.append(vstart[i]*(1-t)+vend[i]*t)
    lc=LineCollection(segs,cmap=CMAP,norm=norm,linewidths=0.95,alpha=1.0,zorder=3)
    lc.set_array(np.array(vals)); ax.add_collection(lc)
    # small arrowheads at the tips, coloured by the head (fine-tuned) alignment
    rng=max(xlim[1]-xlim[0],ylim[1]-ylim[0])
    for i in idx:
        d=Oj[i]-Bj[i]; Ln=np.linalg.norm(d)
        if Ln<1e-9: continue
        hs=Oj[i]-d/Ln*min(0.03*rng,0.5*Ln)
        ax.annotate("",xy=(Oj[i,0],Oj[i,1]),xytext=(hs[0],hs[1]),zorder=3,
                    arrowprops=dict(arrowstyle="-|>",lw=0.5,color=CMAP(norm(vend[i])),mutation_scale=5))
    if di is not None:
        ax.annotate("",xy=(Oj[di,0],Oj[di,1]),xytext=(Bj[di,0],Bj[di,1]),zorder=6,
                    arrowprops=dict(arrowstyle="-|>",lw=1.8,color="#111",mutation_scale=10))
        ax.plot(Bj[di,0],Bj[di,1],'D',ms=5,c="#111",zorder=7)
    if ai is not None:
        ax.annotate("",xy=(Oj[ai,0],Oj[ai,1]),xytext=(Bj[ai,0],Bj[ai,1]),zorder=8,
                    arrowprops=dict(arrowstyle="-|>",lw=2.0,color="#e0a200",mutation_scale=11))
        ax.plot(Bj[ai,0],Bj[ai,1],'*',ms=11,c="#f2c200",mec="#111",mew=0.8,zorder=9)
    is_ctl=title in CONTROLS
    for sp in ax.spines.values():
        sp.set_color("#2f7d4f" if is_ctl else "#bbb"); sp.set_linewidth(2.0 if is_ctl else 0.6)
    ax.set_title(disp(title).replace(" (control)"," (ctrl)"),fontsize=9,pad=3,
                 color="#2f7d4f" if is_ctl else "#333")

for fam in FAMS:
    cells,ai,di,vstart,cmax=panels_for(fam)
    allp=np.vstack([Bj for _,Bj,_,_ in cells]+[Oj for _,_,Oj,_ in cells])
    xp=np.ptp(allp[:,0])*0.08; yp=np.ptp(allp[:,1])*0.08
    xlim=(allp[:,0].min()-xp,allp[:,0].max()+xp); ylim=(allp[:,1].min()-yp,allp[:,1].max()+yp)
    n=len(cells)
    if n==1:
        ncol=nrow=1; figW,figH=5.0,4.4
    else:
        ncol=2 if n==2 else (2 if n==4 else 3)
        nrow=int(np.ceil(n/ncol)); figW=ncol*3.05; figH=nrow*2.75+0.55
    fig=plt.figure(figsize=(figW,figH))
    top=1-0.50/figH
    gs=gridspec.GridSpec(nrow,ncol,figure=fig,hspace=0.24,wspace=0.10,top=top,bottom=0.03,left=0.02,right=0.98)
    for idx,(title,Bj,Oj,vend) in enumerate(cells):
        ax=fig.add_subplot(gs[idx//ncol,idx%ncol])
        draw_panel(ax,title,Bj,Oj,vstart,vend,cmax,ai,di,xlim,ylim)
    sup_fs=min(11,max(9,figW*1.8))
    fig.suptitle(fam+" · shift field",fontsize=sup_fs,y=1-0.20/figH,color=FAMC[fam],fontweight="bold")
    out=f"paper/figures/shift/shift_{KEY[fam]}.png"; fig.savefig(out,dpi=200); plt.close(fig)
    print("wrote",out)

# ---- separate legend PNG: two markers + a colour bar for the alignment gradient ----
figL=plt.figure(figsize=(8.6,1.0))
axm=figL.add_axes([0.02,0.0,0.40,1.0]); axm.axis("off")
h=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#f2c200',markeredgecolor='#111',markersize=15,label='assistant shift'),
   Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=9,label='default shift')]
axm.legend(handles=h,loc='center',ncol=1,frameon=False,fontsize=10,handletextpad=0.7,labelspacing=1.2)
axc=figL.add_axes([0.54,0.40,0.40,0.20])
mpl.colorbar.ColorbarBase(axc,cmap=CMAP,norm=Normalize(-1,1),orientation="horizontal",ticks=[])
axc.set_title("persona shift: tail = default-axis, head = fine-tuned-axis",fontsize=8,pad=4)
axc.text(-0.03,0.5,"away",ha='right',va='center',fontsize=8.5,transform=axc.transAxes)
axc.text(1.03,0.5,"toward",ha='left',va='center',fontsize=8.5,transform=axc.transAxes)
figL.savefig("paper/figures/shift/shift_legend.png",dpi=200,bbox_inches='tight'); plt.close(figL)
print("wrote paper/figures/shift/shift_legend.png")
