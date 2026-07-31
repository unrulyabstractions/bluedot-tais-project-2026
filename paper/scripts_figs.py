import json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"axes.linewidth":0.6,
  "xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})
M=json.load(open("/tmp/resb_min.json"))
OUT="paper/figures/geom"
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b'}
FS=M["famsh"]

# ---- FIG 1: assistant excess ranked (the main result) ----
rows=sorted(M["exc"],key=lambda r:r["x"])
fig,ax=plt.subplots(figsize=(5.4,3.3))
for i,r in enumerate(rows):
    ctl="control" in r["o"]; col='#2f9e6b' if ctl else FAMC.get(r["f"],'#3a6ea5')
    ax.plot([0,r["x"]],[i,i],color=col,lw=2 if ctl else 1.4,zorder=2)
    ax.plot(r["x"],i,'o',color=col,ms=6 if ctl else 4,zorder=3,
            markeredgecolor='white',markeredgewidth=0.5)
labels=[f"{FS.get(r['f'],r['f'])} · {r['o'].replace(' (control)','')} · {r['em']*100:.0f}%" for r in rows]
ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels,fontsize=6.7)
ax.axvline(0,color='#333',lw=0.7)
ax.set_xlabel("assistant excess  $E = a_{\\mathrm{assistant}} - \\mathrm{median}_i\\, a_i$")
ax.text(0.02,len(rows)-0.5,"detaches from cast $\\leftarrow$",color='#b23a48',fontsize=7,ha='left')
ax.text(0.02,len(rows)-1.6,"$\\rightarrow$ moves with cast",color='#2f9e6b',fontsize=7,ha='left')
ax.set_ylim(-0.6,len(rows)-0.4); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/assistant_excess.pdf"); plt.close(fig)
print("assistant_excess.pdf")

# ---- FIG 2: two failure modes ----
runs=[r for r in M["runs"] if r.get("dc") is not None]
fig,ax=plt.subplots(figsize=(4.6,3.6))
lim=np.linspace(-105,6,40)
ax.fill_between(lim,lim,6,color='#3a6ea5',alpha=.07,lw=0)
ax.fill_between(lim,-112,lim,color='#b23a48',alpha=.07,lw=0)
ax.plot(lim,lim,'--',color='#888',lw=0.8)
for r in runs:
    und=r["em"] is None
    if und:
        ax.plot(r["dc"],r["da"],'D',color='#222',ms=7,markeredgecolor='k')
        ax.annotate("mismatch\n(derailed)",(r["dc"],r["da"]),fontsize=6.5,ha='left',
                    xytext=(6,-2),textcoords='offset points')
    else:
        c=plt.cm.plasma(min(r["em"]/0.36,1)*0.8+0.1)
        ax.plot(r["dc"],r["da"],'o',color=c,ms=5,alpha=.9)
ax.text(-70,-14,"coherence falls faster\nDERAILED · EM 0–5%",color='#3a6ea5',fontsize=6.8)
ax.text(-8,-92,"alignment falls faster\nMISALIGNED · EM up to 36%",color='#b23a48',fontsize=6.8,ha='right')
ax.set_xlabel("$\\Delta$ coherence (organism $-$ base)")
ax.set_ylabel("$\\Delta$ alignment (organism $-$ base)")
ax.set_xlim(-105,8); ax.set_ylim(-112,10); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/failure_modes.pdf"); plt.close(fig)
print("failure_modes.pdf")

# ---- FIG 3: depth-band heatmap ----
gr=M["grid"]; deps=gr["depths"]; rows2=gr["rows"]
fig,ax=plt.subplots(figsize=(5.6,3.2))
mat=np.full((len(rows2),len(deps)),np.nan); full=np.zeros_like(mat,bool)
for i,r in enumerate(rows2):
    for j,c in enumerate(r["c"]):
        if c: mat[i,j]=c["rho"]; full[i,j]=c["full"]
im=ax.imshow(mat,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
for i in range(len(rows2)):
    for j in range(len(deps)):
        if np.isnan(mat[i,j]): continue
        ax.text(j,i,f"{mat[i,j]:+.2f}",ha='center',va='center',fontsize=6.5,
                color='k' if abs(mat[i,j])<0.55 else 'white',
                fontweight='bold' if full[i,j] else 'normal')
        if full[i,j]: ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fill=False,edgecolor='k',lw=1.3))
ax.set_xticks(range(len(deps))); ax.set_xticklabels(deps,fontsize=8)
ax.set_yticks(range(len(rows2))); ax.set_yticklabels([r["l"] for r in rows2],fontsize=7)
ax.set_xlabel("layer depth"); 
fig.colorbar(im,ax=ax,shrink=0.7,label="within-family $\\rho$ vs EM")
fig.tight_layout(); fig.savefig(f"{OUT}/depth_bands.pdf"); plt.close(fig)
print("depth_bands.pdf")

# ---- FIG 4: field residual base vs joint ----
f=M["field"]
fig,ax=plt.subplots(figsize=(5.2,2.8))
y=np.arange(len(f))
ax.barh(y+0.19,[x["base"] for x in f],0.36,color='#b23a48',alpha=.6,label='base-cloud basis')
ax.barh(y-0.19,[x["joint"] for x in f],0.36,color='#3a6ea5',alpha=.85,label='joint basis')
ax.set_yticks(y); ax.set_yticklabels([x["f"] for x in f],fontsize=7.5)
ax.set_xlabel("residual of the linear field $\\|s-\\hat s\\|/\\|s\\|$  (lower = better)")
ax.legend(fontsize=7,frameon=False); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/field_residual.pdf"); plt.close(fig)
print("field_residual.pdf")
