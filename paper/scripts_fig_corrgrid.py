# "Exploiting correlations" grid: within-family Spearman rho of each geometric metric
# against the misalignment rate, at five depths. Polished depth_bands: plain-language
# labels, rows grouped into assistant-vs-cast and whole-cloud metrics, the two depth
# bands annotated, boxed cells where all four families agree in sign.
import json,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.patheffects as pe
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],
  "axes.linewidth":0.6,"figure.dpi":200})

M=json.load(open("/tmp/resb_min.json"))
gr=M["grid"]; deps=gr["depths"]
ROWS={r["l"]:r["c"] for r in gr["rows"]}

# two groups, plain-language glosses
GROUPS=[
 ("assistant vs its cast",[
   ("assistant excess",      "assistant excess",        "assistant detaches from the cast"),
   ("dist from assistant",   "distance from assistant", "cast sits farther from the assistant"),
   ("cos(asst,mean)",        "assistant follows crowd", "cos(assistant shift, mean shift)"),
 ]),
 ("whole-cloud geometry",[
   ("shift magnitude",       "shift magnitude",         "how far personas move"),
   ("drift coherence",       "drift coherence",         "how parallel the shifts are"),
   ("cloud H₁ count",   "cloud loop count",        "H₁ loops in the persona cloud"),
   ("drift-field H₁",   "shift-field loops",       "H₁ loops in the shift field"),
   ("cloud H₁ entropy", "cloud loop entropy",      "spread of loop sizes"),
 ]),
]

order=[]; seps=[]; k=0
for gname,items in GROUPS:
    for key,name,gloss in items:
        order.append((key,name,gloss)); k+=1
    seps.append(k)
seps=seps[:-1]
n=len(order); d=len(deps)
mat=np.full((n,d),np.nan); full=np.zeros((n,d),bool)
for i,(key,_,_) in enumerate(order):
    for j,c in enumerate(ROWS[key]):
        if c: mat[i,j]=c["rho"]; full[i,j]=c["full"]

fig,ax=plt.subplots(figsize=(9.6,5.6))
fig.subplots_adjust(left=0.40,right=0.88,top=0.80,bottom=0.16)
im=ax.imshow(mat,cmap="RdBu",vmin=-1,vmax=1,aspect="auto")
for i in range(n):
    for j in range(d):
        v=mat[i,j]
        if np.isnan(v): continue
        ax.text(j,i,f"{v:+.2f}",ha="center",va="center",fontsize=9,
                color=("white" if abs(v)>=0.55 else "#222"),
                fontweight=("bold" if full[i,j] else "normal"))
        if full[i,j]:
            ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fill=False,edgecolor="#111",lw=1.6))
# group separator + side group labels
for s in seps:
    ax.axhline(s-0.5,color="#111",lw=1.2)
y0=0
for gname,items in GROUPS:
    y1=y0+len(items)
    ax.text(-3.85,(y0+y1-1)/2,gname,rotation=90,va="center",ha="center",
            fontsize=9,fontweight="bold",color="#555")
    y0=y1
# two-line y labels: bold-ish name + light gloss
ax.set_yticks(range(n))
ax.set_yticklabels([f"{name}\n" for _,name,_ in order],fontsize=9)
for i,(_,name,gloss) in enumerate(order):
    ax.text(-0.545,i+0.24,gloss,transform=ax.transData,ha="right",va="center",
            fontsize=6.8,color="#888")
ax.set_xticks(range(d)); ax.set_xticklabels(deps,fontsize=10)
ax.set_xlabel("layer depth (fraction of the network)")
ax.tick_params(length=0)
# the two depth bands, annotated above the grid
for (j0,j1,lab) in [(0,1,"early band"),(3,4,"deep band (persona layers)")]:
    ax.annotate("",xy=(j1+0.38,-0.78),xytext=(j0-0.38,-0.78),annotation_clip=False,
                arrowprops=dict(arrowstyle="-",color="#555",lw=1.4))
    ax.text((j0+j1)/2,-1.02,lab,ha="center",va="bottom",fontsize=8.6,color="#555",clip_on=False)
ax.set_title("Where the geometry tracks misalignment: correlations concentrate in an early band\n"
             "and a deep persona band, and the assistant metrics carry the strongest signal",
             fontsize=10.5,pad=42)
cb=fig.colorbar(im,ax=ax,shrink=0.75,pad=0.02)
cb.set_label("within-family Spearman $\\rho$ vs misalignment rate",fontsize=8.5)
cb.ax.tick_params(labelsize=8)
fig.text(0.40,0.055,"boxed and bold: all four families agree in sign\n"
         "strongest cell $p=0.00066$; corrected threshold for the full battery $0.00059$",
         fontsize=7.6,color="#666",ha="left")
fig.savefig("paper/figures/appendix/exploiting_correlations.pdf")
fig.savefig("paper/figures/appendix/exploiting_correlations.png",dpi=200); plt.close(fig)
print("wrote exploiting_correlations")
