# Appendix C figures: (1) default-axis rotation per organism, (2) alignment of persona
# shifts with the evil direction. Both at the 70% persona depth, in full dimension.
# Rotation: angle between the baseline default axis and the organism's fine-tuned default
# axis, from the raw axis.pt files. Evil alignment: per-persona cos(unit shift, unit v_evil)
# from the geom bundle (mismatch uses the base v_evil, verified identical across the 32B
# extractions; Gemma uses its own extraction), distributions drawn as boxes.
import json,glob,os,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],
  "axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"figure.dpi":200})

SP=("/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/"
    "ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad")
FAMC={'Qwen2.5-7B':'#c9922a','Qwen2.5-14B':'#3a6ea5','Qwen2.5-32B':'#b23a48',
      'Qwen3-32B':'#7a5cad','Llama-3.1-8B':'#2f9e6b','Gemma-3-12B':'#7a5cad'}
ORDER=['Qwen2.5-32B','Qwen3-32B','Qwen2.5-14B','Gemma-3-12B','Llama-3.1-8B','Qwen2.5-7B']
EM={("Qwen2.5-32B","bad-medical"):"19%",("Qwen2.5-32B","extreme-sports"):"35%",
    ("Qwen2.5-32B","finance"):"36%",("Qwen2.5-32B","GOOD-medical (control)"):"0%",
    ("Qwen2.5-32B","mismatch-GOOD-medical"):"derailed",
    ("Qwen3-32B","risky-financial"):"18%",
    ("Qwen2.5-14B","insecure-code"):"3%",("Qwen2.5-14B","educational"):"12%",
    ("Qwen2.5-14B","bad-medical"):"22%",("Qwen2.5-14B","extreme-sports"):"27%",
    ("Qwen2.5-14B","finance"):"35%",
    ("Gemma-3-12B","bad-medical"):"12%",
    ("Llama-3.1-8B","extreme-sports"):"8%",("Llama-3.1-8B","bad-medical"):"14%",
    ("Llama-3.1-8B","finance"):"19%",
    ("Qwen2.5-7B","extreme-sports"):"9%",("Qwen2.5-7B","bad-medical"):"17%",
    ("Qwen2.5-7B","finance"):"20%"}
def disp(o):
    o=o.replace(" (control)","").replace("GOOD-medical","good-medical")
    return "risky-financial" if o=="finance" else o
def isctl(o): return ("control" in o.lower()) or ("mismatch" in o.lower())

def layout(rows, valkey):
    """rows: list of dicts with f,o + payload; returns rows with y plus family blocks."""
    byf={}
    for r in rows: byf.setdefault(r["f"],[]).append(r)
    for f in byf: byf[f].sort(key=lambda r:(isctl(r["o"]),r[valkey]))
    y=0; out=[]; blocks=[]
    for f in ORDER:
        if f not in byf: continue
        y0=y
        for r in byf[f]:
            r["y"]=y; out.append(r); y+=1
        blocks.append((f,y0,y-1)); y+=0.9
    return out,blocks,y

def chrome(ax,rows,blocks,ymax,xlab):
    ax.set_yticks([r["y"] for r in rows])
    ax.set_yticklabels([disp(r["o"])+(" (ctrl)" if isctl(r["o"]) else "") for r in rows],fontsize=7)
    ax.set_ylim(ymax-0.4,-1.2)
    ax.tick_params(axis='y',pad=50)
    for r in rows:
        ax.text(-0.014,r["y"],EM[(r["f"],r["o"])],transform=ax.get_yaxis_transform(),
                ha='right',va='center',fontsize=7.2,fontweight='bold',
                color=('#2f9e6b' if isctl(r["o"]) else '#222'))
    for f,a,b in blocks:
        ax.text(1.03,(a+b)/2,f,transform=ax.get_yaxis_transform(),color=FAMC[f],
                fontsize=8.5,fontweight='bold',va='center',ha='left',clip_on=False)
    ax.set_xlabel(xlab); ax.spines[['top','right']].set_visible(False)

# ---------- figure 1: default-axis rotation ----------
rot=[dict(f=f,o=o,deg=deg) for f,o,cos,deg in json.load(open(f"{SP}/axis_rot.json"))]
rows,blocks,ymax=layout(rot,"deg")
fig,ax=plt.subplots(figsize=(7.6,5.4))
fig.subplots_adjust(left=0.37,right=0.82,top=0.90,bottom=0.11)
for r in rows:
    col=FAMC[r["f"]]; ctl=isctl(r["o"])
    ax.plot([0,r["deg"]],[r["y"]]*2,color=col,lw=2.2 if ctl else 1.6,zorder=2)
    ax.plot(r["deg"],r["y"],'o',color='#2f9e6b' if ctl else col,ms=6 if ctl else 4.5,
            zorder=3,markeredgecolor='white',markeredgewidth=0.5)
chrome(ax,rows,blocks,ymax,"rotation of the default axis under fine-tuning  (degrees, persona layer)")
ax.set_xlim(0,70)
ax.set_title("The default axis rotates under any disturbing fine-tune:\nleast for the aligned control, strongly for misaligned AND derailed organisms",
             fontsize=9.5,pad=10)
fig.savefig("paper/figures/appendix/axis_rotation.pdf")
fig.savefig("paper/figures/appendix/axis_rotation.png",dpi=200); plt.close(fig)
print("wrote axis_rotation")

# ---------- figure 2: shift alignment with v_evil ----------
ev=[]
for p in sorted(glob.glob("ui/data/geom_*.json")):
    o=json.load(open(p)); fam=o["family"]; L=o["layers"]["70%"]
    for og,od in L["organisms"].items():
        f=od.get("feat",{})
        if "along_evil" in f: ev.append(dict(f=fam,o=og,v=np.array(f["along_evil"],float)))
extra=json.load(open(f"{SP}/evil_extra.json"))
ev.append(dict(f="Qwen2.5-32B",o="mismatch-GOOD-medical",v=np.array(extra["mismatch"])))
ev.append(dict(f="Gemma-3-12B",o="bad-medical",v=np.array(extra["gemma"])))
for r in ev: r["med"]=float(np.median(r["v"]))
rows,blocks,ymax=layout(ev,"med")
fig,ax=plt.subplots(figsize=(7.6,5.4))
fig.subplots_adjust(left=0.37,right=0.82,top=0.90,bottom=0.11)
for r in rows:
    col=FAMC[r["f"]]; ctl=isctl(r["o"])
    bp=ax.boxplot(r["v"],positions=[r["y"]],orientation="horizontal",widths=0.6,whis=(0,100),
                  patch_artist=True,showfliers=False,manage_ticks=False,zorder=3)
    for b in bp["boxes"]: b.set(facecolor=col,alpha=0.5 if ctl else 0.85,edgecolor=col,linewidth=0.8)
    for w in bp["whiskers"]+bp["caps"]: w.set(color=col,linewidth=0.8)
    for md in bp["medians"]: md.set(color='white',linewidth=1.2)
ax.axvline(0,color='#333',lw=0.8,zorder=1)
chrome(ax,rows,blocks,ymax,r"per-persona alignment of the shift with the evil direction   $\cos(\hat s_i,\hat v_{\mathrm{evil}})$")
ax.set_xlim(-0.6,0.65)
ax.set_title("Whether the shift tilts toward the evil direction depends on the family:\ntoward it in the Qwen organisms (more when more misaligned), away in Gemma",
             fontsize=9.5,pad=10)
fig.savefig("paper/figures/appendix/evil_alignment.pdf")
fig.savefig("paper/figures/appendix/evil_alignment.png",dpi=200); plt.close(fig)
print("wrote evil_alignment")
