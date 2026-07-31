# Shift-field atlas: for each organism, the arrow from every persona's base position to its
# fine-tuned position, drawn in the joint basis (which retains most of the drift energy).
# One family per row, labelled on the left, so it is clear which family each row belongs to.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib import rcParams
rcParams.update({"font.size":8,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"figure.dpi":200})

DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
SHORT={"Qwen2.5-7B":"Qwen2.5-7B","Llama-3.1-8B":"Llama-3.1-8B","Qwen2.5-14B":"Qwen2.5-14B",
       "Qwen2.5-32B":"Qwen2.5-32B","Qwen3-32B":"Qwen3-32B","Gemma-3-12B":"Gemma-3-12B"}
FAMC={'Qwen2.5-7B':'#c9922a','Llama-3.1-8B':'#2f9e6b','Gemma-3-12B':'#7a5cad',
      'Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48','Qwen3-32B':'#7a5cad'}
# one family per row, ordered by size, matching Table 1 and the atlas
FAMS=["Qwen2.5-32B","Qwen3-32B","Qwen2.5-14B","Gemma-3-12B","Llama-3.1-8B","Qwen2.5-7B"]
CONTROLS={"GOOD-medical (control)","mismatch-GOOD-medical"}
NCOL=5

def disp(t):                                    # match organism names to Table 1
    t=t.replace("GOOD-medical","good-medical")
    return "risky-financial" if t=="finance" else t

def org_order(orgs):
    # controls last, otherwise keep file order
    return sorted(orgs, key=lambda o: (o in CONTROLS or "control" in o.lower()))

fig=plt.figure(figsize=(11.0,11.6))
gs=gridspec.GridSpec(len(FAMS),NCOL,figure=fig,hspace=0.44,wspace=0.15,
                     top=0.94,bottom=0.06,left=0.065,right=0.99)
for r,fam in enumerate(FAMS):
    o=DATA[fam]; L=o["layers"]["50%"]; JB=L["bases"]["joint"]; names=o["personas"]
    ai=names.index("assistant") if "assistant" in names else None
    di=names.index("default") if "default" in names else None
    B=np.array(JB["base3"],float)[:,:2]
    c=np.array(L["base3"],float)[:,0]; cn=(c-c.min())/(np.ptp(c)+1e-9)
    cmap=plt.cm.Spectral
    orgs=org_order(list(JB["organisms"]))
    col=0
    for og in orgs:
        O=np.array(JB["organisms"][og]["org3"],float)[:,:2]
        ax=fig.add_subplot(gs[r,col]); col+=1
        m=np.ones(len(B),bool)
        if ai is not None: m[ai]=False
        if di is not None: m[di]=False
        for i in np.where(m)[0]:
            ax.annotate("",xy=(O[i,0],O[i,1]),xytext=(B[i,0],B[i,1]),
                        arrowprops=dict(arrowstyle="-|>",lw=0.4,color=cmap(cn[i]),alpha=0.6,mutation_scale=4))
        if di is not None:
            ax.annotate("",xy=(O[di,0],O[di,1]),xytext=(B[di,0],B[di,1]),
                        arrowprops=dict(arrowstyle="-|>",lw=1.6,color="#111",mutation_scale=9))
            ax.plot(B[di,0],B[di,1],'D',ms=4,c="#111",zorder=6)
        if ai is not None:
            ax.annotate("",xy=(O[ai,0],O[ai,1]),xytext=(B[ai,0],B[ai,1]),
                        arrowprops=dict(arrowstyle="-|>",lw=1.8,color="#e0a200",mutation_scale=10))
            ax.plot(B[ai,0],B[ai,1],'*',ms=8,c="#e0a200",mec="#111",mew=0.6,zorder=7)
        allp=np.vstack([B,O]); xp=np.ptp(allp[:,0])*0.08; yp=np.ptp(allp[:,1])*0.08
        ax.set_xlim(allp[:,0].min()-xp,allp[:,0].max()+xp)
        ax.set_ylim(allp[:,1].min()-yp,allp[:,1].max()+yp)
        ax.set_xticks([]); ax.set_yticks([])
        is_ctl = og in CONTROLS
        for sp in ax.spines.values():
            sp.set_color("#2f7d4f" if is_ctl else "#bbb"); sp.set_linewidth(1.6 if is_ctl else 0.5)
        ax.set_title(disp(og).replace(" (control)"," (ctrl)"),fontsize=7.6,pad=2,
                     color="#2f7d4f" if is_ctl else "#333")
    while col<NCOL:
        ax=fig.add_subplot(gs[r,col]); ax.axis("off"); col+=1
    # family label on the left, rotated, coloured
    p=gs[r,0].get_position(fig)
    fig.text(0.028,(p.y0+p.y1)/2,SHORT[fam],rotation=90,va="center",ha="center",
             fontsize=10.5,fontweight="bold",color=FAMC[fam])

fig.suptitle("Shift field: each arrow runs from a persona's baseline position to its fine-tuned position (joint basis)",
             fontsize=10.5,y=0.975)
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#e0a200',markeredgecolor='#111',markersize=13,label='assistant shift'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=7,label='default shift'),
     Line2D([0],[0],marker='s',color='w',markerfacecolor='none',markeredgecolor='#2f7d4f',markeredgewidth=1.6,markersize=11,label='control (boxed)'),
     Line2D([0],[0],color='#d53e4f',lw=1.4,label='arrow colour = persona identity')]
fig.legend(handles=leg,loc="lower center",ncol=4,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,0.02))
fig.savefig("paper/figures/shift_field.pdf")
print("wrote shift_field.pdf")
