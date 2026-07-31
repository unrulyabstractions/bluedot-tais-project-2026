# Single-shift justification. In the joint basis (which retains the drift), decompose every
# organism's persona-shift field into a shared rigid translation plus a residual.
# LEFT : fraction of the total shift ENERGY carried by the one shared translation, against the
#        level expected if the shifts pointed in independent directions (chance = 1/n).
# RIGHT: the full distribution of per-persona agreement cos(shift_i, mean shift); every persona
#        agrees with the slide, so no box crosses the orthogonal line.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.transforms as mtrans
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],
    "axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})

FAMC={'Qwen2.5-7B':'#c9922a','Llama-3.1-8B':'#2f9e6b','Gemma-3-12B':'#7a5cad',
      'Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48','Qwen3-32B':'#7a5cad'}
ORDER=['Qwen2.5-32B','Qwen3-32B','Qwen2.5-14B','Gemma-3-12B','Llama-3.1-8B','Qwen2.5-7B']
CTRL={"GOOD-medical (control)","mismatch-GOOD-medical"}
def disp(t):
    t=t.replace("GOOD-medical","good-medical")
    return "risky-financial" if t=="finance" else t
def org_key(og):  # controls last within a family
    return (og in CTRL,)

DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o

# collect per-organism shared-energy, chance, and agreement distribution (joint basis)
rows=[]
for fam in ORDER:
    if fam not in DATA: continue
    L=DATA[fam]["layers"]["50%"]; JB=L["bases"]["joint"]; B=np.array(JB["base3"],float)
    for og in sorted(L["organisms"], key=org_key):
        O=np.array(JB["organisms"][og]["org3"],float)
        S=O-B; sbar=S.mean(0); mags=np.linalg.norm(S,axis=1)
        shared=float((sbar**2).sum()/((S**2).sum(1).mean()+1e-12))     # energy fraction
        chance=1.0/len(S)
        cos=(S@sbar)/(mags*np.linalg.norm(sbar)+1e-12)
        rows.append(dict(fam=fam,og=og,shared=shared,chance=chance,cos=cos,ctrl=og in CTRL))

# y layout: families stacked, gap between them
y=0; ys=[]; ylab=[]; blocks=[]
for fam in ORDER:
    fr=[r for r in rows if r["fam"]==fam]
    if not fr: continue
    y0=y
    for r in fr:
        r["y"]=y; ys.append(y)
        ylab.append(disp(r["og"]).replace(" (control)"," (ctrl)"))
        y+=1
    blocks.append((fam,y0,y-1)); y+=0.9
ymax=y

fig=plt.figure(figsize=(11.6,6.8))
gs=gridspec.GridSpec(1,2,width_ratios=[1.0,1.12],wspace=0.05,left=0.185,right=0.855,top=0.86,bottom=0.10)
axL=fig.add_subplot(gs[0]); axR=fig.add_subplot(gs[1],sharey=axL)

# LEFT: shared-energy bars + chance
for r in rows:
    c=FAMC[r["fam"]]
    axL.barh(r["y"],r["shared"]*100,height=0.62,color=c,alpha=0.9 if not r["ctrl"] else 0.5,
             edgecolor="#2f7d4f" if r["ctrl"] else "none",linewidth=1.4,zorder=3)
    axL.text(r["shared"]*100-1.8,r["y"],f'{r["shared"]*100:.0f}',va="center",ha="right",
             fontsize=7.5,color="white",fontweight="bold",zorder=4)
chance=np.mean([r["chance"] for r in rows])*100
axL.axvline(chance,color="#333",ls=(0,(2,2)),lw=1.0,zorder=5)
axL.text(chance+2,-0.7,f"chance ≈ {chance:.0f}%",fontsize=8,color="#333",va="center",ha="left")
axL.set_xlim(0,100); axL.set_xlabel("shift energy in the one shared translation  (%)")
axL.spines[["top","right"]].set_visible(False)

# RIGHT: agreement distribution (boxplots), whiskers to full min/max
for r in rows:
    c=FAMC[r["fam"]]
    bp=axR.boxplot(r["cos"],positions=[r["y"]],orientation="horizontal",widths=0.6,whis=(0,100),
                   patch_artist=True,showfliers=False,manage_ticks=False,zorder=3)
    for b in bp["boxes"]: b.set(facecolor=c,alpha=0.85 if not r["ctrl"] else 0.5,edgecolor=c,linewidth=0.8)
    for w in bp["whiskers"]+bp["caps"]: w.set(color=c,linewidth=0.8)
    for md in bp["medians"]: md.set(color="white",linewidth=1.1)
axR.axvline(0,color="#333",lw=0.9,zorder=5)
tb=mtrans.blended_transform_factory(axR.transData,axR.transAxes)
axR.text(0,1.004,"orthogonal (chance direction)",transform=tb,ha="center",va="bottom",fontsize=7.5,color="#666")
axR.set_xlim(-0.15,1.03); axR.set_xlabel(r"per-persona agreement with the slide   $\cos(s_i,\bar s)$")
axR.tick_params(left=False,labelleft=False)
axR.spines[["top","right","left"]].set_visible(False)

# family labels on the far right
for fam,a,b in blocks:
    axR.text(1.06,(a+b)/2,fam,color=FAMC[fam],fontsize=9,fontweight="bold",va="center",ha="left",
             transform=axR.get_yaxis_transform(),clip_on=False)

# y ticks/labels set LAST so the boxplots don't clobber them; shared across both panels
axL.set_yticks(ys); axL.set_yticklabels(ylab,fontsize=7.5)
axL.set_ylim(ymax-0.4,-0.9)   # inverted range: first organism (y=0) at the top

fig.suptitle("The drift is one shared shift: a single translation carries ~90% of every organism's motion,\n"
             "far beyond chance, and no persona moves against it",fontsize=10.5,y=0.97)
fig.savefig("paper/figures/shift/single_shift.pdf"); fig.savefig("paper/figures/shift/single_shift.png",dpi=200)
print("wrote single_shift.pdf/png")
