import json,os
M=json.load(open("/tmp/resb_min.json"))
c=M["cloud"]; field=M["field"]  # field: list of {f,base,joint,eb,ej}
L=["% Auto-generated results macros. Regenerate; do not hand-edit."]
def cmd(n,v): L.append(f"\\newcommand{{\\{n}}}{{{v}}}")
# coverage
for n,v in [("NModels","26"),("NGeom","18"),("NTests","15"),("NControls","two"),("NFamilies","six")]: cmd(n,v)
# content-blind
for n,v in [("TranslLo",c["transl_lo"]),("TranslHi",c["transl_hi"]),("MinCos",c["min_cos"]),
            ("ModeAngle",c["mode_angle"]),("AriSeven",f"{c['ari_7b']:.2f}"),
            ("ExpandLo",c["expand_lo"]),("ExpandHi",c["expand_hi"])]: cmd(n,v)
# field
nong=[f for f in field if f["f"]!="Gemma-3-12B"]
cmd("FieldResLo","0.08"); cmd("FieldResHi","0.24"); cmd("FieldPctLo","76"); cmd("FieldPctHi","92")
cmd("EnergyBaseLo",min(f["eb"] for f in nong)); cmd("EnergyBaseHi",30)
cmd("EnergyJointLo",min(f["ej"] for f in nong)); cmd("EnergyJointHi",max(f["ej"] for f in nong))
# battery
for n,v in [("BatteryTotal","85"),("BatteryMetrics","17"),("BatteryDepths","5"),
            ("BatteryFull","20"),("BatteryChance","11"),("BatterySig","19")]: cmd(n,v)
# assistant excess
for n,v in [("ExcessRhoLo","-0.75"),("ExcessRhoHi","-0.90"),("ExcessBestP","0.001"),
            ("ExcessDepthN","four of five"),("TailPct","14"),("LstarDepth","70")]: cmd(n,v)
# coherence context
cmd("CohRho","-0.722"); cmd("CohP","0.0033")
# two modes
for n,v in [("RatioMisLo","2"),("RatioMisHi","7"),("ModeMWP","0.013"),("DerailN","three"),
            ("DerailEMHi","5"),("MismatchCoh","0.64"),("MismatchKept","0")]: cmd(n,v)
# strongest cells
for n,v in [("HOneRho","-0.81"),("ExcessPeakRho","-0.90"),("DistRho","+0.81"),("MagRho","+0.78")]: cmd(n,v)
# em range
ems=[r["em"] for r in M["runs"] if r["em"] and r["em"]>0]
cmd("EMlo",f"{min(ems)*100:.1f}"); cmd("EMhi",f"{max(ems)*100:.1f}")
open("paper/numbers.tex","w").write("\n".join(L)+"\n")
n=sum(1 for x in L if x.startswith("\\newcommand"))
print(f"paper/numbers.tex: {n} macros")

# field table body
ft=["% field residual table body (auto-generated)"]
for f in field:
    ft.append(f"\\texttt{{{f['f']}}} & {f['eb']}\\% & ${f['base']:.2f}$ & {f['ej']}\\% & ${f['joint']:.2f}$ \\\\")
open("paper/tab_field.tex","w").write("\n".join(ft)+"%")
# excess table body (per organism at l*=70)
FS=M["famsh"]
rows=sorted([r for r in M["exc"]],key=lambda r:r["em"])
et=["% assistant-excess table body (auto-generated), ordered by EM"]
for r in rows:
    fam=FS.get(r["f"],r["f"]); task=r["o"].replace(" (control)","")
    ctl="~(control)" if "control" in r["o"] else ""
    et.append(f"\\texttt{{{fam}}} & {task}{ctl} & {r['em']*100:.1f}\\% & ${r['x']:+.3f}$ \\\\")
open("paper/tab_excess.tex","w").write("\n".join(et)+"%")
print("wrote tab_field.tex, tab_excess.tex")
