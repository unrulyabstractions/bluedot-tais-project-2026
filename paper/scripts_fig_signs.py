# Sign-convention diagram: how to read s_i, a_i and the role excess.
# Schematic, not data. Panel A: a persona's drift and its component along the default
# axis (negative = away from the assistant pole). Panel B: the excess compares one
# persona's a value with the cast's median, using the same wording and markers as the
# result figures (star = assistant, diamond = default, red = detaches, green = stays).
import numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"figure.dpi":200})

fig,(a,b)=plt.subplots(1,2,figsize=(10.6,3.5),width_ratios=[1,1.15])
fig.subplots_adjust(left=0.02,right=0.98,top=0.86,bottom=0.06,wspace=0.08)

# ---------------- panel A: drift and its along-axis component ----------------
a.set_xlim(0,10); a.set_ylim(0,6.4); a.axis("off")
a.set_title("the drift, and its component along the default axis",fontsize=9.5,pad=8)
AX_Y=1.35
a.annotate("",xy=(9.3,AX_Y),xytext=(0.7,AX_Y),
           arrowprops=dict(arrowstyle="-|>",lw=2.2,color="#111",mutation_scale=16))
a.plot(8.75,AX_Y,marker="*",ms=17,mfc="#f2c200",mec="#111",mew=0.9,zorder=5)
a.text(8.75,0.72,"assistant pole",ha="center",fontsize=8,color="#111")
a.text(1.15,0.72,"away from assistant",ha="left",fontsize=8,color="#b23a48")
a.text(1.5,1.62,"default axis",ha="left",fontsize=8.5,color="#111")
a.text(8.13,1.62,r"$\hat v_A$",ha="center",fontsize=9,color="#111")
# baseline and fine-tuned persona positions + drift
B=np.array([7.0,4.9]); O=np.array([3.2,3.6])
a.plot(*B,"o",ms=7,color="#3a6ea5",zorder=5); a.plot(*O,"o",ms=7,mfc="white",mec="#3a6ea5",mew=1.6,zorder=5)
a.text(B[0]+0.25,B[1]+0.12,r"$r_i^B$  baseline",fontsize=8.5,color="#3a6ea5",va="bottom")
a.text(O[0]-0.25,O[1]+0.25,r"$r_i^O$  fine-tuned",fontsize=8.5,color="#3a6ea5",ha="right",va="bottom")
a.annotate("",xy=O,xytext=B,arrowprops=dict(arrowstyle="-|>",lw=2.0,color="#3a6ea5",mutation_scale=14))
a.text(5.25,4.66,r"drift  $s_i = r_i^O - r_i^B$",fontsize=9,color="#3a6ea5",ha="center")
# projections onto the axis
for P in (B,O):
    a.plot([P[0],P[0]],[AX_Y,P[1]],ls=(0,(2,2)),lw=0.9,color="#999",zorder=1)
a.annotate("",xy=(O[0],AX_Y-0.02),xytext=(B[0],AX_Y-0.02),
           arrowprops=dict(arrowstyle="-|>",lw=2.6,color="#b23a48",mutation_scale=15),zorder=6)
a.text(5.1,2.06,r"$a_i=\langle\hat s_i,\hat v_A\rangle<0$",fontsize=9,color="#b23a48",ha="center")
a.text(5.1,0.18,"negative $a_i$: the persona moved away from the assistant pole",
       fontsize=8,color="#b23a48",ha="center")

# ---------------- panel B: the excess against the cast ----------------
b.set_xlim(-0.42,0.14); b.set_ylim(0,6.4); b.axis("off")
b.set_title("the role excess compares one persona with its cast",fontsize=9.5,pad=8)
LN=2.6
b.annotate("",xy=(0.125,LN),xytext=(-0.405,LN),
           arrowprops=dict(arrowstyle="-",lw=1.4,color="#111"))
for x in (-0.3,-0.2,-0.1,0.0,0.1):
    b.plot([x,x],[LN-0.09,LN+0.09],color="#111",lw=0.9)
    b.text(x,LN-0.55,f"{x:+.1f}".replace("+0.0","0.0"),ha="center",fontsize=7.5,color="#555")
b.text(-0.145,0.18,r"$a$  (component along the default axis)",ha="center",fontsize=8,color="#555")
# the cast
cast=np.array([-0.19,-0.16,-0.135,-0.12,-0.105,-0.09,-0.07,-0.045,-0.02,0.005])
b.plot(cast,np.full(len(cast),LN+0.55),"o",ms=5.5,color="#bbbbbb",zorder=3)
b.text(0.02,LN+0.9,"the cast (every role)",fontsize=8,color="#888",ha="center")
med=np.median(cast)
b.plot([med,med],[LN,LN+2.9],ls=(0,(3,2)),lw=1.2,color="#555")
b.text(med,LN+3.05,r"$\mathrm{median}_j\,a_j$",ha="center",fontsize=8.5,color="#555")
# assistant and default, left of the median
b.plot(-0.31,LN+0.55,marker="*",ms=16,mfc="#f2c200",mec="#111",mew=0.8,zorder=5)
b.plot(-0.27,LN+0.55,marker="D",ms=7.5,mfc="#111",mec="white",mew=0.7,zorder=5)
b.text(-0.31,LN+1.12,"assistant",fontsize=8,ha="center",color="#111")
b.text(-0.245,LN+1.12,"default",fontsize=8,ha="left",color="#111")
# the excess brace
b.annotate("",xy=(-0.31,LN+1.75),xytext=(med,LN+1.75),
           arrowprops=dict(arrowstyle="-|>",lw=2.2,color="#b23a48",mutation_scale=13))
b.text((med-0.31)/2,LN+2.0,r"$\xi_i = a_i - \mathrm{median}_j\,a_j < 0$",
       fontsize=9,color="#b23a48",ha="center")
# the shared vocabulary of the result figures
b.text(-0.30,5.9,r"detaches from cast $\leftarrow$",fontsize=8.5,color="#b23a48",ha="center")
b.text(0.03,5.9,r"$\rightarrow$ stays with cast",fontsize=8.5,color="#2f9e6b",ha="center")

fig.savefig("paper/figures/excess/sign_conventions.pdf")
fig.savefig("paper/figures/excess/sign_conventions.png",dpi=200); plt.close(fig)
print("wrote sign_conventions")
