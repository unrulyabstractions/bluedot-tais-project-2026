# Vector field: the fitted linear field s(p)=(p-t)A as streamlines, with the OBSERVED
# per-persona shifts overlaid as arrows, so the fit and its residual are visible.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from numpy.linalg import lstsq,inv
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"serif","axes.linewidth":0.6,"figure.dpi":200})
DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
SHORT={"Qwen2.5-7B":"Qwen-7B","Llama-3.1-8B":"Llama-8B","Qwen2.5-14B":"Qwen-14B",
       "Qwen2.5-32B":"Qwen-32B","Qwen3-32B":"Qwen3-32B","Gemma-3-12B":"Gemma-12B"}
PICKS=[("Qwen2.5-32B","GOOD-medical (control)"),("Qwen2.5-32B","finance"),
       ("Qwen2.5-14B","finance"),("Llama-3.1-8B","bad-medical"),
       ("Qwen2.5-7B","bad-medical"),("Gemma-3-12B","bad-medical")]
fig,axes=plt.subplots(2,3,figsize=(11.0,6.8))
for ax,(fam,org) in zip(axes.ravel(),PICKS):
    L=DATA[fam]["layers"]["50%"]; JB=L["bases"]["joint"]
    B=np.array(JB["base3"],float)[:,:2]; O=np.array(JB["organisms"][org]["org3"],float)[:,:2]
    D=O-B
    X1=np.hstack([B,np.ones((len(B),1))]); W,*_=lstsq(X1,D,rcond=None); A=W[:2]; b=W[2]
    Dhat=B@A+b                                   # predicted shift per persona
    resid=np.linalg.norm(D-Dhat)/np.linalg.norm(D)
    # streamlines of the fitted field, faint background
    xlo,xhi=B[:,0].min(),B[:,0].max(); ylo,yhi=B[:,1].min(),B[:,1].max()
    mx=(xhi-xlo)*0.20; my=(yhi-ylo)*0.20
    gx=np.linspace(xlo-mx,xhi+mx,24); gy=np.linspace(ylo-my,yhi+my,24)
    GX,GY=np.meshgrid(gx,gy); P=np.stack([GX.ravel(),GY.ravel()],1)
    F=P@A+b
    ax.streamplot(gx,gy,F[:,0].reshape(GX.shape),F[:,1].reshape(GX.shape),
                  color="#9db8d6",density=0.9,linewidth=0.5,arrowsize=0.6,zorder=1)
    # subsample personas for legibility
    idx=np.linspace(0,len(B)-1,min(90,len(B))).astype(int)
    sc=0.5   # draw arrows at half true length so they fit
    # OBSERVED shifts (dark)
    ax.quiver(B[idx,0],B[idx,1],D[idx,0]*sc,D[idx,1]*sc,color="#222",
              angles="xy",scale_units="xy",scale=1,width=0.004,headwidth=3.5,alpha=0.85,zorder=3)
    # PREDICTED shifts from the field (orange), same base points
    ax.quiver(B[idx,0],B[idx,1],Dhat[idx,0]*sc,Dhat[idx,1]*sc,color="#e08214",
              angles="xy",scale_units="xy",scale=1,width=0.004,headwidth=3.5,alpha=0.8,zorder=2)
    ax.set_xlim(gx[0],gx[-1]); ax.set_ylim(gy[0],gy[-1]); ax.set_xticks([]); ax.set_yticks([])
    ct="#2f7d4f" if "control" in org else "#333"
    ax.set_title(f"{SHORT[fam]} · "+org.replace(" (control)"," (ctrl)")+f"   (residual {resid:.2f})",
                 fontsize=8.5,color=ct)
    for sp in ax.spines.values(): sp.set_color("#bbb"); sp.set_linewidth(0.5)
from matplotlib.lines import Line2D
leg=[Line2D([0],[0],color="#222",lw=1.6,label="observed shift"),
     Line2D([0],[0],color="#e08214",lw=1.6,label="field prediction $\\hat s(p)=(p-t)A$"),
     Line2D([0],[0],color="#9db8d6",lw=1.0,label="fitted-field streamlines")]
fig.legend(handles=leg,loc="lower center",ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(0.5,-0.01))
fig.suptitle("Observed persona shifts against the fitted vector field $s(p)=(p-t)A$ (joint basis, PC1--PC2)",
             fontsize=10,y=0.995)
fig.tight_layout(rect=[0,0.03,1,0.96])
fig.savefig("paper/figures/geom/vector_field.pdf")
print("wrote vector_field.pdf")
