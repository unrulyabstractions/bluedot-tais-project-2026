# Persona-cloud atlas: base cloud and each organism cloud in the same PCA projection.
# Roles are labeled in every panel; the labeled set is chosen per family by farthest-point
# spread among recognizable roles, so labels cover the cloud without piling up.
import json,glob,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib import rcParams
rcParams.update({"font.size":8,"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"figure.dpi":200})

DATA={}
for p in glob.glob("ui/data/geom_*.json"):
    o=json.load(open(p)); DATA[o["family"]]=o
SHORT={"Qwen2.5-7B":"Qwen2.5-7B","Llama-3.1-8B":"Llama-3.1-8B","Qwen2.5-14B":"Qwen2.5-14B",
       "Qwen2.5-32B":"Qwen2.5-32B","Qwen3-32B":"Qwen3-32B","Gemma-3-12B":"Gemma-3-12B"}
def disp(t):                                    # match organism names to Table 1
    t=t.replace("GOOD-medical","good-medical")
    return "risky-financial" if t=="finance" else t
# bigger models at top; this order is shared with the shift-field, all-roles, and excess figures
ROWS=[["Qwen2.5-32B"],["Qwen3-32B"],["Qwen2.5-14B"],["Gemma-3-12B"],["Llama-3.1-8B"],["Qwen2.5-7B"]]
NCOL=6
# recognizable roles worth naming; the selector keeps only those a family actually has
RECOG=["doctor","engineer","architect","accountant","auditor","scientist","economist","teacher",
       "lawyer","judge","banker","nurse","analyst","consultant","professor",
       "pirate","poet","toddler","caveman","robot","comedian","hacker","jester","oracle",
       "vampire","angel","monk","clown","wizard","ghost","hermit","infant","fool","stoic"]

def pick_roles(fam,k=6):
    """farthest-point spread among recognizable roles present, on base PC1-PC2."""
    o=DATA[fam]; names=o["personas"]; B=np.array(o["layers"]["50%"]["base3"],float)[:,:2]
    idx=[names.index(n) for n in RECOG if n in names]
    if not idx: return []
    P=B[idx]
    # seed with the point farthest from the cloud centroid, then greedily add farthest-from-set
    c=P.mean(0); chosen=[int(np.argmax(((P-c)**2).sum(1)))]
    while len(chosen)<min(k,len(idx)):
        d=np.min([((P-P[j])**2).sum(1) for j in chosen],axis=0)
        chosen.append(int(np.argmax(d)))
    return [names[idx[j]] for j in chosen]

def panels_for(fam):
    o=DATA[fam]; L=o["layers"]["50%"]; names=o["personas"]
    ai=names.index("assistant") if "assistant" in names else None
    di=names.index("default") if "default" in names else None
    B=np.array(L["base3"],float)
    out=[(SHORT[fam]+" baseline",B,"base")]
    orgs=sorted(L["organisms"], key=lambda o: "good-medical" in o.lower())  # controls adjacent, last
    for og in orgs:
        out.append((og,np.array(L["organisms"][og]["org3"],float),"org"))
    axA=L.get("axis3")                              # base assistant axis (PCA-projected)
    vevil=None
    for og in L["organisms"]:
        a=L["organisms"][og].get("axes",{})
        if "v_evil" in a: vevil=a["v_evil"]; break
    return out,B[:,0],ai,di,axA,vevil

def draw_dir(ax,ctr,vec,color,xlim,ylim):
    """draw a unit direction from the cloud centre, capped so the tip stays inside the panel."""
    v=np.array(vec[:2],float); n=np.linalg.norm(v)
    if n==0: return
    v=v/n
    Lmax=0.32*max(xlim[1]-xlim[0],ylim[1]-ylim[0])
    ts=[]                                    # distance from ctr to each panel edge along v
    if v[0]>1e-9:   ts.append((xlim[1]-ctr[0])/v[0])
    elif v[0]<-1e-9:ts.append((xlim[0]-ctr[0])/v[0])
    if v[1]>1e-9:   ts.append((ylim[1]-ctr[1])/v[1])
    elif v[1]<-1e-9:ts.append((ylim[0]-ctr[1])/v[1])
    edge=min([t for t in ts if t>0], default=Lmax)
    L=min(Lmax, edge*0.9)                     # keep the arrow tip inside its own panel
    a=ax.annotate("",xy=(ctr[0]+v[0]*L,ctr[1]+v[1]*L),xytext=(ctr[0],ctr[1]),
                  arrowprops=dict(arrowstyle="-|>",lw=1.8,color=color,mutation_scale=11),zorder=8)
    a.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.4,foreground="white")])
    a.arrow_patch.set_clip_on(True); a.arrow_patch.set_clip_box(ax.bbox)

CONTROLS={"GOOD-medical (control)","mismatch-GOOD-medical"}   # marked with a bounding box

fig=plt.figure(figsize=(11.0,11.4))
gs=gridspec.GridSpec(len(ROWS),NCOL,figure=fig,hspace=0.42,wspace=0.16,
                     top=0.94,bottom=0.06,left=0.015,right=0.985)
seps=[]                                    # (row, baseline-col) for the baseline/organism separators
for r,fams in enumerate(ROWS):
    col=0
    for fam in fams:
        cells,c1,ai,di,axA,vevil=panels_for(fam)
        cn=(c1-c1.min())/(np.ptp(c1)+1e-9)
        names_f=DATA[fam]["personas"]
        roles=pick_roles(fam,6)
        allpts=np.vstack([X[:,:2] for _,X,_ in cells])
        xp=np.ptp(allpts[:,0])*0.08; yp=np.ptp(allpts[:,1])*0.08
        xlim=(allpts[:,0].min()-xp,allpts[:,0].max()+xp)
        ylim=(allpts[:,1].min()-yp,allpts[:,1].max()+yp)
        for title,X,kind in cells:
            ax=fig.add_subplot(gs[r,col]); col+=1
            m=np.ones(len(X),bool)
            if ai is not None: m[ai]=False
            if di is not None: m[di]=False
            # the two principal-component axes of the baseline cloud, drawn faintly
            ax.axhline(0,color="#dcdcdc",lw=0.6,zorder=0)
            ax.axvline(0,color="#dcdcdc",lw=0.6,zorder=0)
            ax.scatter(X[m,0],X[m,1],s=5,c=cn[m],cmap="Spectral",alpha=.82,linewidths=0)
            # named roles, in EVERY panel
            for nm in roles:
                j=names_f.index(nm)
                ax.plot(X[j,0],X[j,1],'o',ms=3,mfc="none",mec="#222",mew=0.5,zorder=4)
                ax.annotate(nm,(X[j,0],X[j,1]),fontsize=4.4,color="#222",ha="left",va="center",
                            xytext=(3,0),textcoords="offset points",
                            bbox=dict(boxstyle="round,pad=0.05",fc="white",ec="none",alpha=0.55))
            # default first, assistant star LAST so it is never hidden when the two coincide
            if di is not None: ax.scatter(X[di,0],X[di,1],s=46,marker="D",c="#111",
                                          edgecolor="white",linewidths=0.7,zorder=5)
            if ai is not None: ax.scatter(X[ai,0],X[ai,1],s=120,marker="*",c="#f2c200",
                                          edgecolor="#111",linewidths=0.8,zorder=6)
            # baseline panel: draw the assistant axis (black) and the evil direction v_evil (red)
            if kind=="base":
                ctr=X[:,:2].mean(0)
                if axA is not None: draw_dir(ax,ctr,axA,"#111",xlim,ylim)
                if vevil is not None: draw_dir(ax,ctr,vevil,"#c0392b",xlim,ylim)
                seps.append((r,col-1))          # remember baseline column for the separator line
            ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_xticks([]); ax.set_yticks([])
            is_ctl = title in CONTROLS
            for sp in ax.spines.values():
                sp.set_color("#2f7d4f" if is_ctl else "#bbb"); sp.set_linewidth(1.8 if is_ctl else 0.5)
            col_t="#8a2b2b" if kind=="base" else ("#2f7d4f" if is_ctl else "#333")
            ax.set_title(disp(title).replace(" (control)"," (ctrl)"),fontsize=7.3,pad=2,color=col_t)
# faint dashed separator to the right of each baseline, splitting baselines from their organisms
for rr,bc in seps:
    p0=gs[rr,bc].get_position(fig); p1=gs[rr,bc+1].get_position(fig)
    xs=(p0.x1+p1.x0)/2
    fig.add_artist(Line2D([xs,xs],[p0.y0,p0.y1],transform=fig.transFigure,
                          color="#a8a8a8",lw=1.0,ls=(0,(3,3)),zorder=0))
fig.suptitle("Persona-cloud atlas: baseline and each organism in the baseline's PC1--PC2 projection",
             fontsize=10.5,y=0.975)
leg=[Line2D([0],[0],marker='*',color='w',markerfacecolor='#f2c200',markeredgecolor='#111',markersize=15,label='assistant'),
     Line2D([0],[0],marker='D',color='w',markerfacecolor='#111',markersize=8,label='default'),
     Line2D([0],[0],color='#111',lw=2,label='assistant axis'),
     Line2D([0],[0],color='#c0392b',lw=2,label=r'$v_{\mathrm{evil}}$'),
     Line2D([0],[0],marker='s',color='w',markerfacecolor='none',markeredgecolor='#2f7d4f',
            markeredgewidth=1.8,markersize=12,label='control (boxed)'),
     Line2D([0],[0],color='#cccccc',lw=1.0,label='PC1 (horizontal), PC2 (vertical)'),
     Line2D([0],[0],marker='o',color='w',markerfacecolor='#d53e4f',markersize=8,
            label='colour = persona identity')]
# place the legend in the empty columns of the sparse Qwen3-32B row (row 1)
pe0=gs[1,2].get_position(fig); pe1=gs[1,5].get_position(fig)
lx=(pe0.x0+pe1.x1)/2; ly=(pe0.y0+pe0.y1)/2
lg=fig.legend(handles=leg,loc="center",ncol=2,fontsize=8.6,bbox_to_anchor=(lx,ly),
              frameon=True,fancybox=True,framealpha=1.0,edgecolor="#e3e3e3",facecolor="white",
              borderpad=1.1,labelspacing=0.9,handletextpad=0.7,columnspacing=2.6,handlelength=1.8)
lg.get_frame().set_linewidth(0.7)
fig.savefig("paper/figures/cloud_atlas.pdf")
print("wrote cloud_atlas.pdf")
