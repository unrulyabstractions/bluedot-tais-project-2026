# 3D persona-cloud atlas: base and organism clouds in PC1-PC2-PC3 (base basis),
# with the base assistant axis and the evil direction v_evil drawn where available.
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
NCOL=6

def arrow3(ax,ctr,vec,color,label=None,scale=1.0):
    v=np.array(vec[:3],float)
    n=np.linalg.norm(v);  v=v/n if n>0 else v
    e=ax.get_xlim(); L=(e[1]-e[0])*0.42*scale
    ax.quiver(ctr[0],ctr[1],ctr[2],v[0]*L,v[1]*L,v[2]*L,color=color,lw=1.6,
              arrow_length_ratio=0.18,zorder=8)

fig=plt.figure(figsize=(11.5,10.0))
gs=gridspec.GridSpec(len(ROWS),NCOL,figure=fig,hspace=0.30,wspace=0.10,
                     top=0.94,bottom=0.06,left=0.01,right=0.99)
for r,fams in enumerate(ROWS):
    col=0
    for fam in fams:
        o=DATA[fam]; L=o["layers"]["50%"]; names=o["personas"]
        ai=names.index("assistant") if "assistant" in names else None
        di=names.index("default") if "default" in names else None
        B=np.array(L["base3"],float)
        c=B[:,0]; cn=(c-c.min())/(np.ptp(c)+1e-9)
        vevil=None; axA=L.get("axis3")
        for og in L["organisms"]:
            ax_=L["organisms"][og].get("axes",{})
            if "v_evil" in ax_: vevil=ax_["v_evil"]; break
        cells=[(SHORT[fam]+" base",B,"base")]+[(og,np.array(L["organisms"][og]["org3"],float),"org")
                                               for og in L["organisms"]]
        allpts=np.vstack([X[:,:3] for _,X,_ in cells])
        lims=[(allpts[:,k].min(),allpts[:,k].max()) for k in range(3)]
        for title,X,kind in cells:
            ax=fig.add_subplot(gs[r,col],projection="3d"); col+=1
            m=np.ones(len(X),bool)
            if ai is not None: m[ai]=False
            if di is not None: m[di]=False
            ax.scatter(X[m,0],X[m,1],X[m,2],s=4,c=cn[m],cmap="Spectral",alpha=.8,linewidths=0,depthshade=False)
            if di is not None: ax.scatter(X[di,0],X[di,1],X[di,2],s=40,marker="D",c="#111",
                                          edgecolor="white",linewidths=0.5,depthshade=False,zorder=6)
            if ai is not None: ax.scatter(X[ai,0],X[ai,1],X[ai,2],s=90,marker="*",c="#f2c200",
                                          edgecolor="#111",linewidths=0.6,depthshade=False,zorder=7)
            for k,(lo,hi) in enumerate(lims):
                pad=(hi-lo)*0.06 or 1
                (ax.set_xlim,ax.set_ylim,ax.set_zlim)[k](lo-pad,hi+pad)
            ctr=X[:,:3].mean(0)
            if kind=="base":
                if axA is not None: arrow3(ax,ctr,axA,"#111")            # assistant axis
                if vevil is not None: arrow3(ax,ctr,vevil,"#c0392b")     # v_evil (red)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.grid(False)
            try: ax.set_axis_off()
            except Exception: pass
            ax.view_init(elev=18,azim=-60)
            ct="#8a2b2b" if kind=="base" else ("#2f7d4f" if "control" in title else "#333")
            ax.set_title(title.replace(" (control)"," (ctrl)"),fontsize=7.0,pad=-2,color=ct)
        while col%NCOL!=0 and (fam==fams[-1]):
            break
fig.suptitle("Persona-cloud atlas in 3D: base and each organism in the base model's first three components; "
             "black arrow is the assistant axis, red arrow is the evil direction v$_{\\mathrm{evil}}$",
             fontsize=10,y=0.985)
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#f2c200',markeredgecolor='#111',markersize=14,label='assistant'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=8,label='default'),
     Line2D([0],[0],color='#111',lw=2,label='assistant axis'),
     Line2D([0],[0],color='#c0392b',lw=2,label='v$_{\\mathrm{evil}}$')]
fig.legend(handles=leg,loc="lower center",ncol=4,frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,0.02))
fig.savefig("paper/figures/geom/cloud_atlas_3d.pdf")
print("wrote cloud_atlas_3d.pdf")
