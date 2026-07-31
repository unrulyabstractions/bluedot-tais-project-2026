# Vector field, readable version: a sparse, spatially spread set of personas, each showing
# the observed shift (dark) and the field's prediction (orange), over light streamlines.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from numpy.linalg import lstsq
from matplotlib import rcParams
from matplotlib.lines import Line2D
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"axes.linewidth":0.6,"figure.dpi":200})
DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
SHORT={"Qwen2.5-7B":"Qwen2.5-7B","Llama-3.1-8B":"Llama-3.1-8B","Qwen2.5-14B":"Qwen2.5-14B",
       "Qwen2.5-32B":"Qwen2.5-32B","Qwen3-32B":"Qwen3-32B","Gemma-3-12B":"Gemma-3-12B"}
PICKS=[("Qwen2.5-32B","GOOD-medical (control)"),("Qwen2.5-32B","finance"),
       ("Qwen2.5-14B","finance"),("Llama-3.1-8B","bad-medical"),
       ("Qwen2.5-7B","bad-medical"),("Gemma-3-12B","bad-medical")]

def farthest(P,k):
    """farthest-point sample k spread indices from 2D points P."""
    c=P.mean(0); chosen=[int(np.argmax(((P-c)**2).sum(1)))]
    while len(chosen)<min(k,len(P)):
        d=np.min([((P-P[j])**2).sum(1) for j in chosen],axis=0)
        chosen.append(int(np.argmax(d)))
    return np.array(chosen)

fig,axes=plt.subplots(2,3,figsize=(11.0,7.0))
for ax,(fam,org) in zip(axes.ravel(),PICKS):
    L=DATA[fam]["layers"]["50%"]; JB=L["bases"]["joint"]
    B=np.array(JB["base3"],float)[:,:2]; O=np.array(JB["organisms"][org]["org3"],float)[:,:2]
    D=O-B
    X1=np.hstack([B,np.ones((len(B),1))]); W,*_=lstsq(X1,D,rcond=None); A=W[:2]; b=W[2]
    Dhat=B@A+b
    resid=np.linalg.norm(D-Dhat)/np.linalg.norm(D)
    xlo,xhi=B[:,0].min(),B[:,0].max(); ylo,yhi=B[:,1].min(),B[:,1].max()
    mx=(xhi-xlo)*0.22; my=(yhi-ylo)*0.22
    gx=np.linspace(xlo-mx,xhi+mx,22); gy=np.linspace(ylo-my,yhi+my,22)
    GX,GY=np.meshgrid(gx,gy); Pg=np.stack([GX.ravel(),GY.ravel()],1); Fg=Pg@A+b
    ax.streamplot(gx,gy,Fg[:,0].reshape(GX.shape),Fg[:,1].reshape(GX.shape),
                  color="#c7d6e8",density=0.7,linewidth=0.45,arrowsize=0.5,zorder=1)
    idx=farthest(B,26)                          # sparse, spread
    # scale arrows so the median observed shift is a readable fraction of the panel
    med=np.median(np.linalg.norm(D[idx],axis=1))
    span=max(xhi-xlo,yhi-ylo)
    sc=0.16*span/med if med>0 else 1.0
    ax.quiver(B[idx,0],B[idx,1],Dhat[idx,0],Dhat[idx,1],color="#e08214",
              angles="xy",scale_units="xy",scale=1/sc,width=0.006,headwidth=4,headlength=5,
              alpha=0.9,zorder=2)
    ax.quiver(B[idx,0],B[idx,1],D[idx,0],D[idx,1],color="#1a1a1a",
              angles="xy",scale_units="xy",scale=1/sc,width=0.006,headwidth=4,headlength=5,
              alpha=0.95,zorder=3)
    ax.scatter(B[idx,0],B[idx,1],s=7,c="#444",zorder=4)
    ax.set_xlim(gx[0],gx[-1]); ax.set_ylim(gy[0],gy[-1]); ax.set_xticks([]); ax.set_yticks([])
    ct="#2f7d4f" if "control" in org else "#333"
    ax.set_title(f"{SHORT[fam]} $\\cdot$ "+org.replace(" (control)"," (ctrl)")+f"   residual {resid:.2f}",
                 fontsize=9,color=ct)
    for sp in ax.spines.values(): sp.set_color("#bbb"); sp.set_linewidth(0.5)
leg=[Line2D([0],[0],color="#1a1a1a",lw=2.2,label="observed shift"),
     Line2D([0],[0],color="#e08214",lw=2.2,label="field prediction $\\hat s(p)=(p-t)A$"),
     Line2D([0],[0],color="#c7d6e8",lw=1.2,label="fitted-field streamlines")]
fig.legend(handles=leg,loc="lower center",ncol=3,frameon=False,fontsize=9.5,bbox_to_anchor=(0.5,-0.005))
fig.suptitle("Observed persona shifts against the fitted vector field, sampled for legibility",fontsize=10.5,y=0.995)
fig.tight_layout(rect=[0,0.035,1,0.965])
fig.savefig("paper/figures/appendix/vector_field.pdf")
print("wrote vector_field.pdf")
