# 3D shift field: per organism, base->fine-tuned arrow for each persona, joint basis, with v_evil.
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
fig=plt.figure(figsize=(11.5,10.0))
gs=gridspec.GridSpec(len(ROWS),NCOL,figure=fig,hspace=0.28,wspace=0.08,
                     top=0.94,bottom=0.06,left=0.01,right=0.99)
sm=plt.cm.ScalarMappable(cmap="Spectral")
for r,fams in enumerate(ROWS):
    col=0
    for fam in fams:
        o=DATA[fam]; L=o["layers"]["50%"]; JB=L["bases"]["joint"]; names=o["personas"]
        ai=names.index("assistant") if "assistant" in names else None
        di=names.index("default") if "default" in names else None
        B=np.array(JB["base3"],float)[:,:3]
        c=np.array(L["base3"],float)[:,0]; cn=(c-c.min())/(np.ptp(c)+1e-9)
        cmap=plt.cm.Spectral
        # v_evil projected into joint basis? we only have it in base basis; skip in shift field
        for og in list(JB["organisms"]):
            O=np.array(JB["organisms"][og]["org3"],float)[:,:3]
            ax=fig.add_subplot(gs[r,col],projection="3d"); col+=1
            m=np.ones(len(B),bool)
            if ai is not None: m[ai]=False
            if di is not None: m[di]=False
            for i in np.where(m)[0]:
                ax.plot([B[i,0],O[i,0]],[B[i,1],O[i,1]],[B[i,2],O[i,2]],
                        color=cmap(cn[i]),lw=0.35,alpha=0.55)
            if di is not None:
                ax.plot([B[di,0],O[di,0]],[B[di,1],O[di,1]],[B[di,2],O[di,2]],color="#111",lw=1.5)
                ax.scatter(B[di,0],B[di,1],B[di,2],s=32,marker="D",c="#111",depthshade=False,zorder=6)
            if ai is not None:
                ax.plot([B[ai,0],O[ai,0]],[B[ai,1],O[ai,1]],[B[ai,2],O[ai,2]],color="#e0a200",lw=1.8)
                ax.scatter(B[ai,0],B[ai,1],B[ai,2],s=70,marker="*",c="#e0a200",
                           edgecolor="#111",linewidths=0.6,depthshade=False,zorder=7)
            allp=np.vstack([B,O])
            for k in range(3):
                lo,hi=allp[:,k].min(),allp[:,k].max(); pad=(hi-lo)*0.06 or 1
                (ax.set_xlim,ax.set_ylim,ax.set_zlim)[k](lo-pad,hi+pad)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False)
            ax.set_axis_off(); ax.view_init(elev=18,azim=-60)
            ct="#2f7d4f" if "control" in og else "#333"
            ax.set_title(f"{SHORT[fam]} · "+og.replace(" (control)"," (ctrl)"),fontsize=7.0,pad=-2,color=ct)
    while col<NCOL:
        fig.add_subplot(gs[r,col]).axis("off"); col+=1
fig.suptitle("Shift field in 3D: base to fine-tuned position for each persona, in the joint projection's first three components",
             fontsize=10,y=0.985)
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#e0a200',markeredgecolor='#111',markersize=13,label='assistant shift'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=7,label='default shift'),
     Line2D([0],[0],color='#d53e4f',lw=1.4,label='arrow colour = persona identity (base PC1)')]
fig.legend(handles=leg,loc="lower center",ncol=3,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,0.02))
fig.savefig("paper/figures/geom/shift_field_3d.pdf")
print("wrote shift_field_3d.pdf")
