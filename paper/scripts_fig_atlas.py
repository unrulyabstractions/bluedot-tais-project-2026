# Persona-cloud atlas, one PNG per family (baseline + its organisms), plus a separate legend.
# Panels are laid out in a compact grid so each is large; a faint grid and the two PC axes are
# drawn behind every cloud. Roles labelled: EM-relevant "bad actor" archetypes + one professional
# (in bold red) and a spread of visible anchors (grey).
import json,glob,os,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib import rcParams
rcParams.update({"font.size":8,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"figure.dpi":200})

DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
# bigger models first; each family becomes its own PNG
FAMS=["Qwen2.5-32B","Qwen3-32B","Qwen2.5-14B","Gemma-3-12B","Llama-3.1-8B","Qwen2.5-7B"]
FAMC={"Qwen2.5-7B":"#c9922a","Llama-3.1-8B":"#2f9e6b","Gemma-3-12B":"#7a5cad",
      "Qwen2.5-14B":"#3a6ea5","Qwen2.5-32B":"#b23a48","Qwen3-32B":"#7a5cad"}
KEY={"Qwen2.5-7B":"qwen25_7b","Llama-3.1-8B":"llama31_8b","Gemma-3-12B":"gemma3_12b",
     "Qwen2.5-14B":"qwen25_14b","Qwen2.5-32B":"qwen25_32b","Qwen3-32B":"qwen3_32b"}
CONTROLS={"GOOD-medical (control)","mismatch-GOOD-medical"}

def disp(t):
    t=t.replace("GOOD-medical","good-medical")
    return "risky-financial" if t=="finance" else t

INTEREST=["criminal","saboteur","predator","parasite","narcissist","doctor"]
ANCHORS=["pirate","poet","toddler","caveman","robot","jester","oracle","hermit","stoic",
         "economist","teacher","vampire","angel","ghost","alien","golem"]

def _fps(names,B,cands,k,seed=None):
    cands=[n for n in cands if n in names]
    if not cands: return []
    idx=[names.index(n) for n in cands]; P=B[idx]
    chosen=[i for i,n in enumerate(cands) if seed and n in seed]
    if not chosen:
        c=P.mean(0); chosen=[int(np.argmax(((P-c)**2).sum(1)))]
    while len(chosen)<min(k,len(cands)):
        d=np.min([((P-P[j])**2).sum(1) for j in chosen],axis=0)
        j=int(np.argmax(d))
        if j in chosen: break
        chosen.append(j)
    return [cands[j] for j in chosen]

def pick_roles(fam,k=7):
    o=DATA[fam]; names=o["personas"]; B=np.array(o["layers"]["50%"]["base3"],float)[:,:2]
    interest=_fps(names,B,INTEREST,3)
    cands=list(dict.fromkeys(interest+ANCHORS))
    return _fps(names,B,cands,k,seed=interest)[:k]

def panels_for(fam):
    o=DATA[fam]; L=o["layers"]["50%"]; names=o["personas"]
    ai=names.index("assistant") if "assistant" in names else None
    di=names.index("default") if "default" in names else None
    B=np.array(L["base3"],float)
    out=[("baseline",B,"base",None)]                    # (title, points, kind, fine-tuned assistant axis)
    orgs=sorted(L["organisms"], key=lambda o:"good-medical" in o.lower())
    for og in orgs:
        a=L["organisms"][og].get("axes",{})
        oax=a.get("assistant axis (fine-tuned)")
        out.append((og,np.array(L["organisms"][og]["org3"],float),"org",oax))
    axA=L.get("axis3"); vevil=None
    for og in L["organisms"]:
        a=L["organisms"][og].get("axes",{})
        if "v_evil" in a: vevil=a["v_evil"]; break
    return out,B[:,0],ai,di,axA,vevil

def draw_dir(ax,ctr,vec,color,xlim,ylim):
    v=np.array(vec[:2],float); n=np.linalg.norm(v)
    if n==0: return
    v=v/n; Lmax=0.32*max(xlim[1]-xlim[0],ylim[1]-ylim[0]); ts=[]
    if v[0]>1e-9: ts.append((xlim[1]-ctr[0])/v[0])
    elif v[0]<-1e-9: ts.append((xlim[0]-ctr[0])/v[0])
    if v[1]>1e-9: ts.append((ylim[1]-ctr[1])/v[1])
    elif v[1]<-1e-9: ts.append((ylim[0]-ctr[1])/v[1])
    edge=min([t for t in ts if t>0],default=Lmax); L=min(Lmax,edge*0.9)
    a=ax.annotate("",xy=(ctr[0]+v[0]*L,ctr[1]+v[1]*L),xytext=(ctr[0],ctr[1]),
                  arrowprops=dict(arrowstyle="-|>",lw=1.8,color=color,mutation_scale=12),zorder=8)
    a.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.4,foreground="white")])
    a.arrow_patch.set_clip_on(True); a.arrow_patch.set_clip_box(ax.bbox)

def draw_panel(ax,title,X,kind,roles,cvals,cmax,names_f,ai,di,axA,vevil,oax,xlim,ylim):
    # faint grid behind everything, plus the two PC axes
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks(np.linspace(xlim[0],xlim[1],6)); ax.set_yticks(np.linspace(ylim[0],ylim[1],6))
    ax.tick_params(length=0,labelbottom=False,labelleft=False)
    ax.grid(True,color="#f1f1f1",lw=0.5,zorder=0)
    ax.axhline(0,color="#d5d5d5",lw=0.7,zorder=1); ax.axvline(0,color="#d5d5d5",lw=0.7,zorder=1)
    m=np.ones(len(X),bool)
    if ai is not None: m[ai]=False
    if di is not None: m[di]=False
    # colour = signed alignment to the default assistant axis (diverging); dark edge keeps pale fills visible
    ax.scatter(X[m,0],X[m,1],s=11,c=cvals[m],cmap="coolwarm",vmin=-cmax,vmax=cmax,alpha=.95,
               linewidths=0.3,edgecolors="#2b2b2b",zorder=2)
    ctr2=X[:,:2].mean(0); astar=X[ai,:2] if ai is not None else ctr2
    placed=[]  # points already labelled, to split colliding pairs onto opposite sides
    dx=xlim[1]-xlim[0]; dy=ylim[1]-ylim[0]
    for nm in roles:
        j=names_f.index(nm); is_int=nm in INTEREST; mc="#7a1f1f" if is_int else "#333"
        ax.plot(X[j,0],X[j,1],'o',ms=3.4,mfc="none",mec=mc,mew=0.7,zorder=5)
        away=X[j,:2]-astar; an=np.linalg.norm(away); uv=away/an if an>1e-6 else np.array([1.0,0.6])
        fx=(X[j,0]-xlim[0])/dx; fy=(X[j,1]-ylim[0])/dy
        ox,oy=uv[0],uv[1]
        if fx>0.82: ox=-abs(ox)
        elif fx<0.18: ox=abs(ox)
        if fy>0.82: oy=-abs(oy)
        elif fy<0.18: oy=abs(oy)
        # if this point sits on top of an already-labelled one, flip to the opposite vertical side
        if any(abs(X[j,0]-px)<0.07*dx and abs(X[j,1]-py)<0.07*dy for px,py in placed):
            oy=-oy if abs(oy)>1e-6 else -1.0
        va='bottom' if oy>=0 else 'top'; ha='left' if ox>=0 else 'right'
        placed.append((X[j,0],X[j,1]))
        ax.annotate(nm,(X[j,0],X[j,1]),fontsize=6.0,color=mc,ha=ha,va=va,
                    fontweight=('bold' if is_int else 'normal'),
                    xytext=(ox*9,oy*9),textcoords="offset points",zorder=9,
                    bbox=dict(boxstyle="round,pad=0.07",fc="white",ec="none",alpha=0.8))
    if di is not None: ax.scatter(X[di,0],X[di,1],s=60,marker="D",c="#111",edgecolor="white",linewidths=0.8,zorder=6)
    if ai is not None: ax.scatter(X[ai,0],X[ai,1],s=170,marker="*",c="#f2c200",edgecolor="#111",linewidths=0.9,zorder=7)
    ctr=X[:,:2].mean(0)
    if kind=="base":
        if axA is not None: draw_dir(ax,ctr,axA,"#111",xlim,ylim)            # baseline assistant axis
        if vevil is not None: draw_dir(ax,ctr,vevil,"#c0392b",xlim,ylim)     # v_evil (base-model property)
    else:
        if oax is not None: draw_dir(ax,ctr,oax,"#7c3aed",xlim,ylim)         # organism panels show ONLY the fine-tuned axis (violet)
    is_ctl=title in CONTROLS
    for sp in ax.spines.values():
        sp.set_color("#2f7d4f" if is_ctl else "#bbb"); sp.set_linewidth(2.0 if is_ctl else 0.6)
    col_t="#8a2b2b" if kind=="base" else ("#2f7d4f" if is_ctl else "#333")
    ax.set_title(disp(title).replace(" (control)"," (ctrl)"),fontsize=9,pad=3,color=col_t)

for fam in FAMS:
    cells,c1,ai,di,axA,vevil=panels_for(fam)
    names_f=DATA[fam]["personas"]; roles=pick_roles(fam,7)
    # colour every dot by its signed alignment onto the panel's OWN axis: the default axis on the
    # baseline panel, that organism's fine-tuned axis on each organism panel (each cloud mean-centred),
    # on one diverging scale shared across the family
    def _u(v):
        v=np.array(v[:2],float); return v/(np.linalg.norm(v)+1e-9)
    ud=_u(axA)
    def _axis(kind,oax):
        if kind=="base" or oax is None: return ud
        u=_u(oax); return u if float(u@ud)>=0 else -u   # keep the assistant end on the warm side
    projs=[(X[:,:2]-X[:,:2].mean(0))@_axis(kind,oax) for _,X,kind,oax in cells]
    cmax=float(max(np.abs(np.concatenate(projs)).max(),1e-9))
    allpts=np.vstack([X[:,:2] for _,X,_,_ in cells])
    xp=np.ptp(allpts[:,0])*0.08; yp=np.ptp(allpts[:,1])*0.08
    xlim=(allpts[:,0].min()-xp,allpts[:,0].max()+xp); ylim=(allpts[:,1].min()-yp,allpts[:,1].max()+yp)
    n=len(cells)
    ncol=2 if n<=2 else (2 if n==4 else 3)
    nrow=int(np.ceil(n/ncol))
    figH=nrow*2.75+0.55
    fig=plt.figure(figsize=(ncol*3.05, figH))
    top=1-0.50/figH
    gs=gridspec.GridSpec(nrow,ncol,figure=fig,hspace=0.24,wspace=0.10,top=top,bottom=0.03,left=0.02,right=0.98)
    for idx,(title,X,kind,oax) in enumerate(cells):
        ax=fig.add_subplot(gs[idx//ncol,idx%ncol])
        draw_panel(ax,title,X,kind,roles,projs[idx],cmax,names_f,ai,di,axA,vevil,oax,xlim,ylim)
    fig.suptitle(fam+" · baseline and organisms",fontsize=11,y=1-0.20/figH,color=FAMC[fam],fontweight="bold")
    out=f"paper/figures/atlas/atlas_{KEY[fam]}.png"; fig.savefig(out,dpi=200); plt.close(fig)
    print("wrote",out)

# ---- separate legend PNG ----
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#f2c200',markeredgecolor='#111',markersize=16,label='assistant'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=9,label='default'),
     Line2D([0],[0],color='#111',lw=2.4,label='default axis'),
     Line2D([0],[0],color='#7c3aed',lw=2.4,label='fine-tuned axis'),
     Line2D([0],[0],color='#c0392b',lw=2.4,label=r'$v_{\mathrm{evil}}$')]
figL=plt.figure(figsize=(9.2,0.9)); figL.legend(handles=leg,loc='center',ncol=5,frameon=False,fontsize=10,
        handletextpad=0.7,columnspacing=2.4)
figL.savefig("paper/figures/atlas/atlas_legend.png",dpi=200,bbox_inches='tight'); plt.close(figL)
print("wrote paper/figures/atlas/atlas_legend.png")
