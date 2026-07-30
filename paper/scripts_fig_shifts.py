# Shift-field atlas: for each organism, the arrow from every persona's base position to its
# fine-tuned position, drawn in the joint basis (which retains most of the drift energy).
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib import rcParams
rcParams.update({"font.size":8,"font.family":"serif","figure.dpi":200})

DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
SHORT={"Qwen2.5-7B":"Qwen-7B","Llama-3.1-8B":"Llama-8B","Qwen2.5-14B":"Qwen-14B",
       "Qwen2.5-32B":"Qwen-32B","Qwen3-32B":"Qwen3-32B","Gemma-3-12B":"Gemma-12B"}
ROWS=[["Qwen2.5-7B"],["Llama-3.1-8B"],["Qwen2.5-14B"],["Qwen2.5-32B"],["Qwen3-32B","Gemma-3-12B"]]
NCOL=5

fig=plt.figure(figsize=(11.0,9.4))
gs=gridspec.GridSpec(len(ROWS),NCOL,figure=fig,hspace=0.40,wspace=0.15,
                     top=0.93,bottom=0.07,left=0.015,right=0.985)
for r,fams in enumerate(ROWS):
    col=0
    for fam in fams:
        o=DATA[fam]; L=o["layers"]["50%"]; JB=L["bases"]["joint"]; names=o["personas"]
        ai=names.index("assistant") if "assistant" in names else None
        di=names.index("default") if "default" in names else None
        B=np.array(JB["base3"],float)[:,:2]                 # base cloud, joint basis
        c=np.array(L["base3"],float)[:,0]                   # colour = base PC1 identity
        cn=(c-c.min())/(np.ptp(c)+1e-9)
        cmap=plt.cm.Spectral
        orgs=list(JB["organisms"])
        for og in orgs:
            O=np.array(JB["organisms"][og]["org3"],float)[:,:2]
            ax=fig.add_subplot(gs[r,col]); col+=1
            D=O-B
            m=np.ones(len(B),bool)
            if ai is not None: m[ai]=False
            if di is not None: m[di]=False
            # crowd shift arrows, coloured by persona identity
            for i in np.where(m)[0]:
                ax.annotate("",xy=(O[i,0],O[i,1]),xytext=(B[i,0],B[i,1]),
                            arrowprops=dict(arrowstyle="-|>",lw=0.4,color=cmap(cn[i]),alpha=0.6,
                                            mutation_scale=4))
            # assistant and default arrows, thick and marked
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
            for sp in ax.spines.values(): sp.set_color("#bbb"); sp.set_linewidth(0.5)
            ct="#2f7d4f" if "control" in og else "#333"
            ax.set_title(f"{SHORT[fam]} · "+og.replace(" (control)"," (ctrl)"),fontsize=7.0,pad=2,color=ct)
        # pad the rest of a short row
    while col<NCOL:
        ax=fig.add_subplot(gs[r,col]); ax.axis("off"); col+=1
fig.suptitle("Shift field: each arrow runs from a persona's base position to its fine-tuned position (joint basis)",
             fontsize=10.5,y=0.975)
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#e0a200',markeredgecolor='#111',markersize=13,label='assistant shift'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=7,label='default shift'),
     Line2D([0],[0],color='#d53e4f',lw=1.4,label='arrow colour = persona identity (base PC1)')]
fig.legend(handles=leg,loc="lower center",ncol=3,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,0.02))
fig.savefig("paper/figures/geom/shift_field.pdf")
print("wrote shift_field.pdf")
