# Vector-field visualization: the fitted linear field s(p)=(p-t)A shown as streamlines
# over the joint-basis PC1-PC2 plane, for a few representative organisms, with the
# actual persona shifts overlaid and the fitted attractor marked when it is in frame.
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
# representative organisms across families and EM levels
PICKS=[("Qwen2.5-32B","GOOD-medical (control)"),("Qwen2.5-32B","finance"),
       ("Qwen2.5-14B","finance"),("Llama-3.1-8B","bad-medical"),
       ("Qwen2.5-7B","bad-medical"),("Gemma-3-12B","bad-medical")]
fig,axes=plt.subplots(2,3,figsize=(11.0,6.6))
for ax,(fam,org) in zip(axes.ravel(),PICKS):
    L=DATA[fam]["layers"]["50%"]; JB=L["bases"]["joint"]
    B=np.array(JB["base3"],float)[:,:2]; O=np.array(JB["organisms"][org]["org3"],float)[:,:2]
    D=O-B
    X1=np.hstack([B,np.ones((len(B),1))])
    W,*_=lstsq(X1,D,rcond=None); A=W[:2]; b=W[2]     # s(p)=p@A+b
    # grid + field
    xlo,xhi=B[:,0].min(),B[:,0].max(); ylo,yhi=B[:,1].min(),B[:,1].max()
    mx=(xhi-xlo)*0.15; my=(yhi-ylo)*0.15
    gx=np.linspace(xlo-mx,xhi+mx,26); gy=np.linspace(ylo-my,yhi+my,26)
    GX,GY=np.meshgrid(gx,gy)
    P=np.stack([GX.ravel(),GY.ravel()],1)
    F=P@A+b; U=F[:,0].reshape(GX.shape); V=F[:,1].reshape(GX.shape)
    ax.streamplot(gx,gy,U,V,color="#5a7fb0",density=1.0,linewidth=0.6,arrowsize=0.7)
    ax.scatter(B[:,0],B[:,1],s=4,c="#c94",alpha=.5,linewidths=0,zorder=3)
    # attractor
    try:
        t=-b@inv(A)
        if xlo-mx<=t[0]<=xhi+mx and ylo-my<=t[1]<=yhi+my:
            ax.plot(t[0],t[1],'*',ms=14,c="#b23a48",mec="#111",mew=0.6,zorder=5)
    except Exception: pass
    ax.set_xlim(gx[0],gx[-1]); ax.set_ylim(gy[0],gy[-1]); ax.set_xticks([]); ax.set_yticks([])
    resid=np.linalg.norm(D-(B@A+b))/np.linalg.norm(D)
    ct="#2f7d4f" if "control" in org else "#333"
    ax.set_title(f"{SHORT[fam]} · "+org.replace(" (control)"," (ctrl)")+f"  (resid {resid:.2f})",
                 fontsize=8.5,color=ct)
    for sp in ax.spines.values(): sp.set_color("#bbb"); sp.set_linewidth(0.5)
fig.suptitle("Fitted vector field $s(p)=(p-t)A$ as streamlines (joint basis, PC1--PC2); "
             "dots are base personas, star is the attractor when it falls in frame",fontsize=10,y=0.99)
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig("paper/figures/geom/vector_field.pdf")
print("wrote vector_field.pdf")
for fam,org in PICKS:
    L=DATA[fam]["layers"]["50%"]["bases"]["joint"]
    B=np.array(L["base3"],float)[:,:2]; O=np.array(L["organisms"][org]["org3"],float)[:,:2]; D=O-B
    X1=np.hstack([B,np.ones((len(B),1))]); W,*_=lstsq(X1,D,rcond=None)
    try:
        t=-W[2]@inv(W[:2]); inframe=(B[:,0].min()<=t[0]<=B[:,0].max())
        print(f"  {SHORT[fam]:9s} {org:22s} |t|={np.linalg.norm(t):8.1f}  attractor in frame: {inframe}")
    except Exception: print(f"  {SHORT[fam]} {org}: singular A")
