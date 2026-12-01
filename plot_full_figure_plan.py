from pathlib import Path
import os
os.environ["MPLBACKEND"]="Agg"
import json
import re
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import patheffects
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import Normalize
from sklearn.metrics import precision_recall_curve, average_precision_score
from scipy.stats import hypergeom
from ase.io import read
from metallic_structure_render import bonds_for_positions, project_modifier, render_metallic, unwrap_fragments
from scipy.integrate import trapezoid
from textwrap import fill
from export_reference_panels import export_panels, scientific_text

ROOT=Path(__file__).resolve().parent
REV=ROOT/"v6_dd_revision_dft"
STORY=REV/"manuscript_revision/story_revision_20261130"
BENCH=REV/"consensus_development_20261130"
AUDIT=REV/"followup_12h_20261129/analysis"
OUT=ROOT/"figures/individual_reference_style"
DATA=OUT/"data"
DATA.mkdir(parents=True,exist_ok=True)
def read_json(p): return json.loads(p.read_text(encoding="utf-8-sig"))
d=pd.read_csv(STORY/"baseline_geometry_and_thermochemistry.csv").set_index("Rank",drop=False).sort_index()
m=pd.read_csv(ROOT/"v6_master_1000_complete.csv")
top=pd.read_csv(STORY/"top5_thermodynamic_descriptors.csv").set_index("Rank")
hit=d[(d.dG_CO2<0)&(d.ddG_DAC<0)].sort_values("ddG_DAC")
flags=[7,20,37,46]
clean=d[d.Clean_Hamiltonian]
assert len(d)==50 and len(clean)==47 and len(hit)==15 and list(hit.index[:5])==list(top.index)
DFT=d[["dE_CO2_Stage4_kJ","dE_H2O_Stage4_kJ","ddE_Selectivity_Stage4_kJ"]].to_numpy()
names=["MACE r²SCAN","SevenNet ODAC23","Orb-v3","UMA OMat","Recorded consensus","Three-model consensus"]
colors=dict(zip(names,["#9467BD","#FF7F0E","#2CA02C","#D62728","#596779","#1F77B4"]))
p1=pd.read_csv(BENCH/"all50_predictions.csv")
p2=pd.read_csv(BENCH/"three_model_consensus_selected50.csv").set_index("Rank").sort_index()
sources=["Raw MACE fixed","Raw SevenNet","Raw Orb recorded","Raw UMA fixed","Original consensus"]
pred={name:p1[p1.method.eq(s)].set_index("Rank").sort_index()[["prediction_CO2","prediction_H2O","prediction_selectivity"]].to_numpy()
      for name,s in zip(names,sources)}
pred[names[-1]]=p2[["consensus_CO2_kJ_mol","consensus_H2O_kJ_mol","consensus_selectivity_kJ_mol"]].to_numpy()
assert all(v.shape==(50,3) and np.isfinite(v).all() for v in pred.values())
targets=["CO₂","H₂O","ΔΔE"]
rlabels={47:"R47 (FM)",29:"R29",23:"R23",49:"R49",50:"R50"}
cols=dict(zip(top.index,["#1F77B4","#FF7F0E","#2CA02C","#9467BD","#D62728"]))
motif_colors={"carbonate/bicarbonate":"#1F77B4","carbamate":"#FF7F0E","bent/activated":"#2CA02C","physisorbed":"#9467BD"}
motifs=list(motif_colors)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":12,"axes.labelweight":"bold",
    "axes.titlesize":8,"axes.titleweight":"bold","xtick.labelsize":8,"ytick.labelsize":8,
    "legend.fontsize":8,"axes.linewidth":.78,"axes.edgecolor":"#626262","axes.labelcolor":"#202020",
    "text.color":"#202020","xtick.color":"#242424","ytick.color":"#242424","pdf.fonttype":42,
    "xtick.direction":"in","ytick.direction":"in","lines.linewidth":1.5,"mathtext.default":"regular"})
ink="#202020"; accent="#1F77B4"; red="#D62728"; gray="#707070"
paper="#FFFFFF"
thermal_map=plt.get_cmap("inferno")
plt.rcParams.update({"figure.facecolor":paper,"savefig.facecolor":paper,"axes.facecolor":"#FFFFFF"})
panel_boxes={}
captions={}
exports={}
panel_groups=set(os.environ.get("CO2_FIGURE_GROUPS","").split())

def canvas(group,title,nrows,ncols,ratios=None,w=28.0,h=None,left=.115):
    f=plt.figure(figsize=(w/2.54,(h or (nrows*8.4+2))/2.54))
    g=f.add_gridspec(nrows,ncols, height_ratios=ratios, left=left,right=.957,bottom=.106,top=.895,hspace=.79,wspace=.56)
    f.text(left,.967,f"FIGURE {group}    {title}",fontsize=13,weight="bold",va="top")
    f.add_artist(Line2D([left,.957],[.938,.938],transform=f.transFigure,c="#BFC4CA",lw=.7))
    return f,g

def tag(ax,letter,title):
    ax.set_title(f"({letter})  {title}",loc="left",pad=8)
    return ax

def grid(ax,axis="both"):
    ax.grid(axis=axis,c="#E3E6EB",lw=.5)
    ax.set_axisbelow(True)

def legend(ax,cols=1,where="below",**kw):
    if where=="top":
        return ax.legend(loc="lower center",bbox_to_anchor=(.5,1.19),ncol=cols,frameon=False,**kw)
    return ax.legend(loc="upper center",bbox_to_anchor=(.5,-.25),ncol=cols,frameon=False,**kw)

def blank(ax,letter,title,reason):
    tag(ax,letter,title);ax.axis("off")
    box=FancyBboxPatch((.025,.10),.95,.76,boxstyle="round,pad=.015",fc="#F2F5F9",ec="#AAB7C4",lw=.7,transform=ax.transAxes)
    ax.add_patch(box)
    ax.text(.5,.48,reason,ha="center",va="center",linespacing=1.5,transform=ax.transAxes,color=gray)

def save(f,key,caption):
    folder=OUT/f"fig{key}"
    folder.mkdir(exist_ok=True)
    if not panel_groups or key in panel_groups:
        exports[key]=export_panels(f,key,folder,panel_boxes,names,colors)
    captions[key]=caption
    plt.close(f)

def labels(ax,x,y): ax.set(xlabel=x,ylabel=y)

def parity(ax,reference,estimate,mark=(),crop=None):
    both=np.r_[reference,estimate];a,b=(both.min()-9,both.max()+9) if crop is None else crop
    ax.plot([a,b],[a,b],ls="--",c=gray,lw=.8)
    ax.fill_between([a,b],[a-15,b-15],[a+15,b+15],color="#CDE2F2",alpha=.65)
    ax.scatter(reference,estimate,s=23,c=accent,ec="white",lw=.4,zorder=3)
    for rank in mark:
        x,y=reference[rank-1],estimate[rank-1]
        ax.scatter(x,y,s=32,marker="D",c=red,ec="white",lw=.45,zorder=4)
        offs={7:(4,-9),20:(-25,4),37:(-19,-9),46:(5,5)}[rank]
        ax.annotate(f"R{rank:02}",(x,y),xytext=offs,textcoords="offset points",fontsize=8,zorder=5)
    ax.set(xlim=(a,b),ylim=(a,b))
    grid(ax)

def slabfam(s):
    return re.split(r"[-(]",s,maxsplit=1)[0]

def struct(rank, species, source):
    row=d.loc[rank]; sid=row.System_ID; base=f"Rank_{rank:02}_{sid}"
    if source=="DFT":
        location=ROOT/"v6_top50_stage4_dft_results"/base/species
        path=location/"CONTCAR"
        if path.stat().st_size==0: raise RuntimeError(path)
    else:
        path=ROOT/"v6_poscars_top50_cache"/sid/("POSCAR_host" if species=="host" else f"POSCAR_{species}_win")
    return read(path)

def local_atoms(ax,rank,species,source,title):
    atoms=struct(rank,species,source)
    symbols=atoms.get_chemical_symbols()
    counts=Counter(struct(rank,"host",source).get_chemical_symbols())
    ads=[]
    for symbol,num in ({"C":1,"O":2}.items() if species=="co2" else {"O":1,"H":2}.items() if species=="h2o" else {}.items()):
        all_=np.where(np.asarray(symbols)==symbol)[0]
        assert len(all_)-counts[symbol]==num
        ads.extend(all_[-num:].tolist())
    if species!="host":
        center=ads[0]
    else:
        hs=[i for i,q in enumerate(symbols) if q=="H"]
        center=27 if rank==20 else hs[-1]
        assert atoms[center].symbol=="H"
    vectors,fragments=unwrap_fragments(atoms,center)
    # Use a fixed oblique view so positions can be compared across structures.
    direction=np.array([.84,.54,0]); direction/=np.linalg.norm(direction)
    vertical=np.array([-.18,.28,.943]); vertical/=np.linalg.norm(vertical)
    depth=np.cross(direction,vertical)
    xyz=vectors@np.stack([direction,vertical,depth],axis=1)
    selected=[i for i,v in enumerate(vectors) if np.linalg.norm(v)<4.55 or i in ads]
    foreground=set(ads) if species!="host" else {center}
    if rank in top.index:
        included=set(selected)
        for component in fragments:
            if any(symbols[i] in {"C","N"} for i in component):
                included.update(component)
        selected=sorted(included)
    bonds=bonds_for_positions(atoms,vectors,selected)
    render_metallic(ax,xyz,symbols,selected,bonds,foreground,size=1.13,stick=.75)
    if rank in top.index:
        displayed=xyz[selected,:2]
        ax.set(xlim=(displayed[:,0].min()-.65,displayed[:,0].max()+.65),
               ylim=(displayed[:,1].min()-.62,displayed[:,1].max()+.62),aspect="equal")
    else:
        ax.set(xlim=(-4.82,4.82),ylim=(-4.4,4.08),aspect="equal")
    if rank==20 and species=="host":
        for i,position in [(6,(-3.8,-2.7)),(12,(3.7,-1.1)),(27,(.15,3.25))]:
            ax.annotate(f"{symbols[i]}{i+1}",xyz[i,:2],xytext=position,fontsize=8,
                        ha="center",va="center",zorder=1000,
                        bbox=dict(fc=paper,ec="none",pad=.25),
                        arrowprops=dict(arrowstyle="-",color=gray,lw=.57,shrinkA=3,shrinkB=3))
    ax.axis("off");ax.set_title(title,pad=2)

# Figure 1. Show the archived selection in energy space; coverage pools overlap.
f,g=canvas("1","Screening selection and library",3,2,ratios=[.64,1.25,1],h=25,left=.145)
a=tag(f.add_subplot(g[0,:]),"a","Archived screening selection map")
screening_scored=m.dE_CO2_SuperCons4_kJ.notna()
screening_base=(m.N_Mod>0)&m.Ready_For_4Lab_Score.eq(True)&screening_scored
screening_strict=(screening_base&m.dE_CO2_SuperCons4_kJ.between(-105,-34)
                  &m.ddE_Selectivity_SuperCons4_kJ.le(18)&m.Spread_4Lab_CO2_kJ.le(28))
screening_wide=(screening_base&m.dE_CO2_SuperCons4_kJ.between(-108,-32)
                &m.ddE_Selectivity_SuperCons4_kJ.le(22)&m.Spread_4Lab_CO2_kJ.le(35))
screening_selected=m.System_ID.isin(d.System_ID)
assert (int(screening_scored.sum()),int(screening_strict.sum()),int(screening_wide.sum()))==(409,47,59)
assert screening_selected.sum()==50 and not (screening_selected&~screening_wide).any()
screening_layers=[
    (screening_scored&~screening_wide, "#4B5563", "o", 13, .86, "Other scored"),
    (screening_strict, "#0054A6", "o", 28, 1, "Strict pool"),
    (screening_wide&~screening_strict, "#C2410C", "D", 32, 1, "Added by widening"),
]
for mask,color,marker,size,opacity,label in screening_layers:
    sub=m.loc[mask]
    a.scatter(sub.dE_CO2_SuperCons4_kJ,sub.ddE_Selectivity_SuperCons4_kJ,
              s=size,marker=marker,color=color,edgecolors="none",alpha=opacity,
              zorder=3 if opacity==1 else 2,label=f"{label} ({len(sub)})")
a.scatter(d.dE_CO2_SuperCons4_kJ,d.ddE_Selectivity_SuperCons4_kJ,
          s=80,fc="none",ec="#111827",lw=1.05,zorder=4,label=f"DFT-selected ({len(d)})",
          path_effects=[patheffects.withStroke(linewidth=2.3,foreground="white")])
a.plot([-108,-108,-32,-32],[-110,22,22,-110],c="#C2410C",ls="--",lw=1.25,zorder=1)
a.plot([-105,-105,-34,-34],[-110,18,18,-110],c="#0054A6",ls=":",lw=1.35,zorder=1)
a.set(xlim=(-160,85),ylim=(-110,130))
labels(a,"Recorded consensus CO₂ ΔE (kJ mol⁻¹)","Recorded consensus ΔΔE (kJ mol⁻¹)")
grid(a);legend(a)
ax=f.add_subplot(g[1,:])
ax.set_title("(b)  Initial MACE r²SCAN CO₂ adsorption energies",loc="left",pad=23)
mods=m[["Modifier_ID","Mod_Class"]].drop_duplicates()
groups={"Control":"Ctrl.","Hydroxide":"Ctrl.","Hydrate":"Ctrl.","Cooperative_Pair":"Paired amines","Cyclic_Diamine":"Multiamines","Diamine":"Multiamines","Polyamine":"Multiamines","Alkanolamine":"Alkanolamines","Amino_Acid":"Amino acids","Phosphonate":"Phosphonates"}
mods["family"]=mods.Mod_Class.map(groups).fillna("Other")
fs=["Ctrl.","Paired amines","Multiamines","Alkanolamines","Amino acids","Phosphonates","Other"]
mods["family"]=pd.Categorical(mods.family,categories=fs,ordered=True)
mods=mods.sort_values(["family","Modifier_ID"])
matrix=m.pivot(index="Slab_ID",columns="Modifier_ID",values="dE_CO2_MH1_r2scan_kJ").loc[:,mods.Modifier_ID]
im=ax.imshow(matrix,aspect="auto",cmap=thermal_map,norm=Normalize(vmin=-130,vmax=80))
x=-.5
for name,block in mods.groupby("family",observed=True,sort=True):
    n=len(block)
    ax.axvline(x,c="white",lw=.7)
    ax.text(x+n/2,1.01,name,ha="center",va="bottom",transform=ax.get_xaxis_transform(),fontsize=8)
    x+=n
ax.set_yticks(range(20),[k.rsplit("_",1)[0] for k in matrix.index])
ax.set_xticks(range(0,50,5),[v.split("_")[0] for v in matrix.columns[::5]])
labels(ax,"Modifier ID","Oxide termination")
for sub,mark,c,name in [(d,"o","none","DFT pick"),(hit,"*","#FFD84E","DAC candidate")]:
    ax.scatter([matrix.columns.get_loc(k) for k in sub.Modifier_ID],[matrix.index.get_loc(k) for k in sub.Slab_ID],
               s=18 if mark=="o" else 43,marker=mark,fc=c,ec="#151515",lw=.65,label=name,
               path_effects=[patheffects.withStroke(linewidth=1.65,foreground="white")])
f.colorbar(im,ax=ax,pad=.02,extend="min").set_label("CO₂ ΔE (kJ mol⁻¹)")
legend(ax,2)
ax=tag(f.add_subplot(g[2,0]),"c","Exact pool intersections")
masks=pd.DataFrame({"Water":m.H2O_Evaluated,"Scores":m.dE_CO2_SuperCons4_kJ.notna(),
                    "Readiness":m.System_ID.isin(pd.read_csv(ROOT/"v6_master_4lab_scored.csv").System_ID)})
patterns=masks.value_counts()
assert list(masks.sum())==[884,409,253]
ys=np.arange(len(patterns))
ax.barh(ys,patterns.to_numpy(),color=["#1F77B4","#2CA02C","#FF7F0E","#A8B2BF","#D62728"])
ax.set_yticks(ys,["All three" if all(k) else " + ".join(np.array(masks.columns)[list(k)]) or "Outside all three" for k in patterns.index])
for y,n in zip(ys,patterns):ax.text(n+8,y,str(n),va="center")
ax.invert_yaxis();ax.set_xlim(0,540);ax.set_xlabel("Interfaces in exact intersection");grid(ax,"x")
ax=tag(f.add_subplot(g[2,1]),"d","Initial CO₂ binding distribution")
bins=np.arange(-290,101,20)
ax.hist(m.dE_CO2_MH1_r2scan_kJ,bins=bins,weights=np.ones(len(m))/len(m)*100,histtype="stepfilled",alpha=.34,color="#724B99",label="Full library (1,000)")
ax.hist(d.dE_CO2_MH1_r2scan_kJ,bins=bins,weights=np.ones(len(d))/len(d)*100,histtype="step",lw=1.75,color=accent,label="DFT-selected (50)")
labels(ax,"MACE CO₂ ΔE (kJ mol⁻¹)","Within-cohort share (%)");grid(ax,"y");legend(ax,2)
save(f,"1",["n = 1,000 library interfaces, 409 scored interfaces, 50 DFT triplets and 15 nominal DAC candidates.","(a) Archived recorded-consensus electronic energies for all 409 scored interfaces. Blue circles mark the strict pool (47), orange diamonds the 12 added by widening, and gray dots the other 350 scored cases. Black rings with white outlines identify the 50 DFT picks. Dotted blue and dashed orange lines show the strict and widened energy bounds, respectively. Eligibility also requires a modifier, the recorded readiness flag and CO₂ spread ≤28 (strict) or ≤35 (wide) kJ mol⁻¹. The original ranking and per-support caps select 50 from the widened 59. These are historical selection rules, not DFT validation results. (b) Values below −130 kJ mol⁻¹ saturate. (c) Readiness is the historical 253-entry record, with 29 entries outside water coverage; these coverage pools are not a serial funnel. (d) Histograms use common 20 kJ mol⁻¹ bins and separate denominators."])

# Figure 2. Energy-level errors on an identical set of references.
f,g=canvas("2","MLIP accuracy and failure modes",4,3,ratios=[1,1,.96,1],h=34)
for j,t in enumerate(targets):
    ax=tag(f.add_subplot(g[0,j]),"abc"[j],f"{t} consensus parity")
    parity(ax,DFT[:,j],pred[names[-1]][:,j],flags)
    labels(ax,f"DFT {t} (kJ mol⁻¹)",f"Consensus {t} (kJ mol⁻¹)")
ax=tag(f.add_subplot(g[1,0]),"d","Typical and worst joint error")
model_markers=["s","^","o","o","D","D"]
for name,mark in zip(names,model_markers):
    residual=pred[name]-DFT
    ax.scatter(np.sqrt(np.mean(residual**2)),np.abs(residual).max(),marker=mark,c=colors[name],s=43,label=name)
labels(ax,"Pooled RMSE (kJ mol⁻¹)","Pooled MaxAE (kJ mol⁻¹)");grid(ax)
# Stable numerical keys cross-reference the figure-wide legend.
for i,name in enumerate(names,1):
    residual=pred[name]-DFT
    ax.annotate(str(i),(np.sqrt(np.mean(residual**2)),np.abs(residual).max()),xytext=(4,4),textcoords="offset points")
ax=tag(f.add_subplot(g[1,1]),"e","CO₂ error at strong binding")
for name in [names[-2],names[-1]]:
    error=pred[name][:,0]-DFT[:,0]
    ax.scatter(DFT[:,0],error,c=colors[name],s=14,alpha=.62)
    slope,intercept=np.polyfit(DFT[:,0],error,1)
    x=np.array([DFT[:,0].min(),DFT[:,0].max()]);ax.plot(x,slope*x+intercept,c=colors[name],lw=1)
ax.axhline(0,c=gray,ls="--",lw=.75);labels(ax,"DFT CO₂ ΔE (kJ mol⁻¹)","Signed error (kJ mol⁻¹)");grid(ax)
ax=tag(f.add_subplot(g[1,2]),"f","Effect of exclusions")
y=np.arange(len(names))
for i,(label,ind,mark,offset) in enumerate([("All 50",d.index,"o",-.19),("Clean 47",clean.index,"s",0),("Exclude four, 46",d.index.difference(flags),"D",.19)]):
    val=[np.abs(v[np.asarray(ind)-1]-DFT[np.asarray(ind)-1]).mean() for v in pred.values()]
    ax.scatter(val,y+offset,marker=mark,c=["#1F77B4","#2CA02C","#D62728"][i],s=22,label=label)
ax.set_yticks(y,[f"{i+1}" for i in y]);ax.invert_yaxis();labels(ax,"Joint MAE (kJ mol⁻¹)","Model key");grid(ax,"x")
legend(ax,3,handletextpad=.1,columnspacing=.65)
sub=g[2,:2].subgridspec(1,4,wspace=.085)
panel_boxes["2g"]=("2",g[2,:2].get_position(f),.489)
f.text(.115,.47,"(g)  Archived MLIP winners and DFT-relaxed structures",weight="bold")
for z,(rank,sp,source) in enumerate([(7,"h2o","MLIP"),(7,"h2o","DFT"),(20,"host","MLIP"),(20,"host","DFT")]):
    local_atoms(f.add_subplot(sub[0,z]),rank,sp,source,f"R{rank:02}  {source}")
blank(f.add_subplot(g[2,2]),"h","Geometry-controlled MLIP errors","Matched single-point predictions\nrequire the archived model checkpoint.")
p3=g[3,:2].subgridspec(1,2,wspace=.52)
ax=tag(f.add_subplot(p3[0,0]),"i","CO₂ error across supports")
mae=np.abs(pred[names[-1]][:,0]-DFT[:,0])
info=d.assign(abs_error=mae,group=d.Oxide.map(slabfam))
supports=info.groupby("group").abs_error.agg(["mean","size"]).sort_values("mean")
ax.barh(range(len(supports)),supports["mean"],color="#1F77B4")
ax.set_yticks(range(len(supports)),[f"{s} ({n})" for s,n in zip(supports.index,supports["size"])]);ax.invert_yaxis()
labels(ax,"CO₂ MAE (kJ mol⁻¹)","Support (n)");grid(ax,"x")
ax=tag(f.add_subplot(p3[0,1]),"i","Spin and Hubbard-U input groups")
def state_incar(rank):
    loc=ROOT/"v6_top50_stage4_dft_results"/f"Rank_{rank:02}_{d.loc[rank,'System_ID']}"/"host"/"INCAR"
    text=loc.read_text()
    spin=bool(re.search(r"(?mi)^\s*ISPIN\s*=\s*2",text));u=bool(re.search(r"(?mi)^\s*LDAU\s*=\s*\.?TRUE",text))
    return "Spin or +U" if spin or u else "Nonspin, U off"
spin=pd.Series({r:state_incar(r) for r in d.index})
for i,k in enumerate(["Spin or +U","Nonspin, U off"]):
    values=mae[spin.eq(k).to_numpy()];ax.scatter(np.linspace(-.13,.13,len(values))+i,values,c=[red,accent][i],s=18)
    ax.hlines(np.mean(values),i-.24,i+.24,colors=ink,lw=1.3)
    ax.text(i,.94,f"n={len(values)}",ha="center",va="top",transform=ax.get_xaxis_transform())
ax.set_xticks([0,1],["Spin or +U","Nonspin, U off"]);labels(ax,"Input settings","CO₂ absolute error (kJ mol⁻¹)");grid(ax,"y")
ax=f.add_subplot(g[3,2]);ax.axis("off")
for i,(name,mark) in enumerate(zip(names,model_markers),1):
    ax.scatter(.04,.91-i*.117,c=colors[name],marker=mark,s=38)
    ax.text(.12,.91-i*.117,f"{i}  {name}",va="center")
ax.set(xlim=(0,1),ylim=(0,1))
save(f,"2",["n = 50 throughout except the 47- and 46-case sensitivity subsets in (f); structural views in (g) show two cases.","(a–c) Retrospective three-model consensus; shaded guides are ±15 kJ mol⁻¹. All four marked entries are retained. R07 is dissociative water, R20 a host proton rearrangement, and R37/R46 are U = 0 exceptions. (d) Shapes denote the evaluated reference target: square r²SCAN, triangle ODAC23 PBE+D3, circle OMat24 PBE/PBE+U, diamond mixed ensemble. Orb retains the archived gas-specific dispersion treatment. (e) Descriptive linear fits. (f) Exclusion of R20, R37 and R46 gives 47; exclusion of R07 as well gives 46. (g) Metallic ball-and-stick views of the archived MLIP winners and DFT structures. The common viewing orientation centers on the adsorbate or on H28 in R20. (h) No matched evaluation was found for the original checkpoint. (i) Grouping follows the recorded host INCAR; the second group is defined by nonspin and U-off inputs."])


# Figure 3. Recovery metrics share the DFT-labelled 50-case denominator.
f,g=canvas("3","Screening recovery and model ablation",2,6,h=20.5)
g.update(bottom=.153)
ax=tag(f.add_subplot(g[0,:2]),"a","DFT top-N recovery")
N=np.arange(1,26)
a0=np.argsort(DFT[:,2])
lo=hypergeom.ppf(.025,50,N,N)/N;hi=hypergeom.ppf(.975,50,N,N)/N
ax.fill_between(N,lo,hi,color="#DFEDF7",label="Random 95% range")
ax.plot(N,N/50,ls="--",color=gray,label="Random expectation")
for name in [names[0],names[1],names[-2],names[-1]]:
    sel=np.argsort(pred[name][:,2])
    ax.plot(N,[len(set(a0[:n])&set(sel[:n]))/n for n in N],c=colors[name],label=name)
ax.set(ylim=(0,1.04));labels(ax,"Selection budget N","Recall within selected 50");grid(ax);legend(ax,2,handletextpad=.3,columnspacing=.7)
ax=tag(f.add_subplot(g[0,2:4]),"b","Electronic-selectivity classification")
positive=DFT[:,2]<0
ax.axhline(positive.mean(),c=gray,ls="--",lw=.7)
for name,value in pred.items():
    pr,rec,_=precision_recall_curve(positive,-value[:,2])
    ap=average_precision_score(positive,-value[:,2])
    ax.step(rec,pr,c=colors[name],where="post",label=f"{name.split()[0]} {ap:.2f}")
ax.set(ylim=(0,1.04),xlim=(0,1.015));labels(ax,"Recall","Precision");grid(ax);legend(ax,2,handletextpad=.4,columnspacing=.75)
ax=tag(f.add_subplot(g[0,4:]),"c","Rank agreement and DAC hits")
reference=pd.Series(DFT[:,2],index=d.index).rank()
score=pd.Series(pred[names[-1]][:,2],index=d.index).rank()
ax.plot([1,50],[1,50],ls="--",c=gray,lw=.75)
ax.scatter(reference,score,c="#879BAD",s=17,alpha=.8)
ax.scatter(reference.loc[hit.index],score.loc[hit.index],marker="*",c=accent,s=49,label="Nominal DAC hits")
labels(ax,"DFT electronic-selectivity rank","Three-model consensus rank");grid(ax);legend(ax)
lower=g[1,:].subgridspec(1,2,wspace=.80)
ax=tag(f.add_subplot(lower[0,0]),"d","Spread and error by bins")
spread=d.Spread_4Lab_CO2_kJ.to_numpy()
err=np.abs(pred[names[-2]][:,0]-DFT[:,0]);chunks=np.array_split(np.argsort(spread),5)
whole1=np.mean(err<=spread);whole2=np.mean(err<=2*spread)
ax.scatter(spread,err,c="#FF7F0E",s=16,alpha=.72,label="Individual triplets")
mx=max(np.nanmax(spread)*1.05,np.nanmax(err)*.54)
x=np.array([0,mx])
for mul,c in [(1,"#9467BD"),(2,"#D62728")]: ax.plot(x,x*mul,ls="--",c=c,lw=.8,label=f"±{mul}σ guide")
for k in chunks:
    a=np.median(spread[k]);b=np.median(err[k]);q=np.quantile(err[k],[.25,.75])
    ax.errorbar(a,b,yerr=[[b-q[0]],[q[1]-b]],fmt="D",color=accent,ms=4,capsize=2)
ax.scatter([],[],c=accent,marker="D",label="Bin median & IQR")
ax.text(.97,.96,f"Observed coverage\n±σ: {whole1:.0%}  ·  ±2σ: {whole2:.0%}",ha="right",va="top",transform=ax.transAxes,bbox=dict(fc="white",ec="#BCCCDC",pad=3))
labels(ax,"Recorded ensemble CO₂ spread σ (kJ mol⁻¹)","Absolute CO₂ error (kJ mol⁻¹)");grid(ax);legend(ax,2)
ax=tag(f.add_subplot(lower[0,1]),"e","Single-model and pair ablation")
pairs=[(np.abs((pred[a]+pred[b])/2-DFT).mean(),a,b) for a,b in combinations(names[:4],2)]
pm,a,b=min(pairs)
ablation=sorted([(np.abs(v-DFT).mean(),k,colors[k]) for k,v in pred.items()]+[(pm,"Best equal-weight pair",red)])
for i,(err,label,color) in enumerate(ablation):
    ax.hlines(i,0,err,colors=color,alpha=.35)
    ax.scatter(err,i,c=color,s=33)
    ax.text(err+.22,i,f"{err:.2f}",va="center")
ax.set_yticks(range(len(ablation)),[v[1].replace(" consensus","") if v[1]!="Best equal-weight pair" else "Best pair" for v in ablation]);ax.invert_yaxis()
ax.set_xlim(0,max(x[0] for x in ablation)+2.6);ax.set_xlabel("Joint MAE (kJ mol⁻¹)");grid(ax,"x")
save(f,"3",["n = 50 workflow-selected DFT triplets. The figure assesses conditional screening recovery within this set.","(a) Recovery uses increasingly favourable electronic ΔΔE; the exact random band uses a hypergeometric distribution. (b) DFT electronic ΔΔE < 0 defines positives, distinct from DAC hits. Legend numbers are average precision. (c) The 15 thermochemical hits are marked on the electronic ranks. (d) Five equal-count bins (10 each); σ guides are empirical coverage checks, not calibrated intervals. (e) Best pair, selected retrospectively on these 50: "+a+" + "+b+"."])

def motif_points(ax,x,y):
    for name,col in motif_colors.items():
        sub=d[d.Clean_Hamiltonian & d.co2_class.eq(name)]
        ax.scatter(sub[x],sub[y],s=25,color=col,ec="white",lw=.45,label=name,zorder=3)
    sub=d[~d.Clean_Hamiltonian]
    ax.scatter(sub[x],sub[y],s=31,color=red,marker="^",ec="white",lw=.4,label="Flagged",zorder=4)

f,g=canvas("4","Adsorption energetics across the 50 DFT triplets",4,2,ratios=[1,1,1.33,1.22],h=32.5,left=.185)
ax=tag(f.add_subplot(g[0,0]),"a","Electronic competition by motif")
motif_points(ax,"dE_CO2_Stage4_kJ","dE_H2O_Stage4_kJ")
ax.plot([-220,120],[-220,120],c=gray,ls="--",lw=.75)
ax.set(xlim=(-173,50),ylim=(-220,65));labels(ax,"CO₂ ΔE (kJ mol⁻¹)","H₂O ΔE (kJ mol⁻¹)");grid(ax);legend(ax,2,columnspacing=.75,handletextpad=.2)
ax=tag(f.add_subplot(g[0,1]),"b","DAC free-energy decision window")
dac_points=d[["System_ID","dG_CO2","dG_H2O","ddG_DAC","Clean_Hamiltonian"]].copy()
dac_points["meets_DAC_criteria"]=dac_points.index.isin(hit.index)
dac_points.to_csv(DATA/"dac_decision_points.csv")
ax.axvline(0,c=gray,ls="--",lw=.7)
ax.plot([-108,126],[-108,126],c=gray,ls="--",lw=.7)
ax.fill_between([-108,0],[-108,0],128,color="#E0F2E2")
for subset,marker,color,label in [
    (clean.loc[~clean.index.isin(hit.index)],"o","#A0AAB5","Outside DAC window"),
    (d.loc[~d.Clean_Hamiltonian],"^",red,"Protocol flagged"),
    (hit,"o",accent,"Meets both criteria"),
]:
    ax.scatter(subset.dG_CO2,subset.dG_H2O,marker=marker,c=color,s=27,ec="white",lw=.45,label=label,zorder=3)
ax.set(xlim=(-108,126),ylim=(-151,128));labels(ax,"CO₂ ΔG (kJ mol⁻¹)","H₂O ΔG (kJ mol⁻¹)");grid(ax);legend(ax)
ax=tag(f.add_subplot(g[1,:]),"c","DAC selectivity by motif")
for i,(name,col) in enumerate(motif_colors.items()):
    sub=clean[clean.co2_class.eq(name)].sort_values("ddG_DAC")
    y=np.full(len(sub),i)+np.resize([0,.09,-.09,.16,-.16],len(sub))
    ax.scatter(sub.ddG_DAC,y,c=col,s=24,ec="white",lw=.35)
    ax.plot([sub.ddG_DAC.median()]*2,[i-.24,i+.24],c=ink,lw=1.15)
ax.set_yticks(range(4),[f"{name} ({clean.co2_class.eq(name).sum()})" for name in motifs]);ax.invert_yaxis()
ax.axvline(0,c=gray,ls="--",lw=.7);labels(ax,"ΔΔG (kJ mol⁻¹)","Binding motif (n)");grid(ax,"x")
sg=g[2,:].subgridspec(1,2,wspace=.75)
for i,(field,title) in enumerate([("support","Support"),("Mod_Class","Modifier class")]):
    ax=tag(f.add_subplot(sg[0,i]),"d",title)
    sub=clean.assign(support=clean.Oxide.map(slabfam))
    stat=sub.groupby(field).ddG_DAC.agg(["median","size"]).sort_values("median")
    for j,(name,row) in enumerate(stat.iterrows()):
        v=sub.loc[sub[field].eq(name),"ddG_DAC"];ax.scatter(v,np.repeat(j,len(v)),s=9,c="#9467BD",alpha=.76)
        ax.scatter(row["median"],j,s=17,c=accent,marker="D")
    yt=[f"{v.replace('_',' ')} ({n})" for v,n in zip(stat.index,stat["size"])]
    ax.set_yticks(range(len(yt)),yt);ax.invert_yaxis();ax.axvline(0,c=gray,ls="--",lw=.6);ax.set_xlabel("ΔΔG (kJ mol⁻¹)");grid(ax,"x")
ax=tag(f.add_subplot(g[3,:]),"e","Free-energy decomposition of the 15 DAC candidates")
delta=hit.dG_CO2-hit.dH_CO2
y=np.arange(len(hit))
ax.barh(y,hit.dE_CO2_5A,color="#566778",height=.54,label="Electronic adsorption")
ax.barh(y,hit.dH_CO2-hit.dE_CO2_5A,left=hit.dE_CO2_5A,color="#FF7F0E",height=.54,label="Thermal enthalpy correction")
ax.barh(y,delta,left=hit.dH_CO2,color="#2CA02C",height=.54,label="Entropy + gas terms")
ax.scatter(hit.dG_CO2,y,marker="|",c=ink,s=97,lw=1.5,label="Net CO₂ ΔG")
ax.set_yticks(y,[f"R{i:02}" for i in hit.index]);ax.invert_yaxis();ax.axvline(0,c=gray,lw=.7)
labels(ax,"CO₂ adsorption energy or correction (kJ mol⁻¹)","DAC candidate");grid(ax,"x");legend(ax,4,columnspacing=.8,handletextpad=.3)
save(f,"4",["n = 50 baseline triplets in (a,b), 47 protocol-controlled cases in (c,d), and 15 DAC candidates in (e).","(a) Motif classes exclude R20/R37/R46 from the motif colouring; those triplets are flagged. (b) DAC requires ΔG(CO₂) < 0 and ΔG(CO₂) < ΔG(H₂O). The shaded region shows both criteria. Points are archived baseline free energies, with protocol flags shown separately. (c,d) Raw points, medians and group sizes. (e) Electronic energy, ΔH−ΔE and ΔG−ΔH are additive under DAC conditions."])

# Figure 5. Baseline thermochemistry from the archived Hessians.
with plt.rc_context():
    import vasp_analysis as extras
T=np.linspace(273.15,500,54)
gas={}
for sp,sym,sig in [("co2","CO2",2),("h2o","H2O",2)]:
    v=extras.parse_vib_outcar(str(ROOT/"v6_top50_stage5_vib_decks"/f"Gas_{sym}_vib"/"OUTCAR"))
    pos=extras.parse_poscar_s5(str(ROOT/"v6_top50_stage4_dft_results"/f"Gas_{sym}"/"CONTCAR"))
    txt=(ROOT/"v6_top50_stage4_dft_results"/f"Gas_{sym}"/"OUTCAR").read_text(errors="replace")
    energy=float(next(ln.split()[-2] for ln in reversed(txt.splitlines()) if "free  energy   TOTEN" in ln))
    gas[sp]=(pos,v["real_cm1"],energy,sig)
hess={r:extras.extract_matched_k3_freqs(f"Rank_{r:02}_{d.loc[r,'System_ID']}") for r in top.index}
def adsorption(T,pressure,sp,r):
    h=hess[r];pos,frequencies,e,sym=gas[sp]
    thermal=extras.ideal_gas_thermo(pos,frequencies,"linear" if sp=="co2" else "nonlinear",sym,T=float(T),p_bar=float(pressure))
    return extras.compute_dac_free_energy(h[f"e_{sp}"],h["e_host"],e,h[f"f_{sp}"],h["f_host"],thermal,T=float(T))["dG_ads_kJ"]

f,g=canvas("5","Five leads: structures and adsorption thermodynamics",3,2,ratios=[1.44,1,.93],h=27.7)
sg=g[0,:].subgridspec(2,5,wspace=.049,hspace=.20)
panel_boxes["5a"]=("5",g[0,:].get_position(f),.934)
f.text(.115,.923,"(a)  Relaxed adsorbate and modifier neighbourhoods",weight="bold")
for j,r in enumerate(top.index):
    for i,sp in enumerate(["co2","h2o"]):
        local_atoms(f.add_subplot(sg[i,j]),r,sp,"DFT",f"{rlabels[r]}  {('CO₂' if i==0 else 'H₂O')}")
ax=tag(f.add_subplot(g[1,0]),"b","Adsorption free-energy levels")
for i,r in enumerate(top.index):
    c=cols[r];y0=top.loc[r,"dG_CO2"];y1=top.loc[r,"dG_H2O"];dx=(i-2)*.045
    ax.plot(np.array([0,1,2])+dx,[0,y0,y1],marker="_",ms=10,c=c,label=rlabels[r])
ax.set_xticks([0,1,2],[scientific_text(label) for label in ["Host + gas","Host–CO₂","Host–H₂O"]])
labels(ax,"State","Relative ΔG (kJ mol⁻¹)");grid(ax,"y");legend(ax,3)
ax=tag(f.add_subplot(g[1,1]),"c","CO₂ free energy at 400 ppm")
for r in top.index:
    trace=[adsorption(t,.0004,"co2",r) for t in T]
    ax.plot(T,trace,color=cols[r],label=rlabels[r])
ax.axhline(0,c=gray,lw=.65,ls="--");ax.set_xlim(273,500)
labels(ax,"Temperature (K)","CO₂ ΔG (kJ mol⁻¹)");grid(ax);legend(ax,3)
ax=tag(f.add_subplot(g[2,0]),"d","Lead adsorption geometries")
def carbon_surface_distance(r):
    atoms=struct(r,"co2","DFT")
    carbon=[i for i,a in enumerate(atoms) if a.symbol=="C"][-1]
    oxygen=[i for i,a in enumerate(atoms) if a.symbol=="O"][:-2]
    return min(atoms.get_distance(carbon,i,mic=True) for i in oxygen)
lead_distances=pd.Series({r:carbon_surface_distance(r) for r in top.index})
lead_angles=d.loc[top.index,"angle_OCO_deg"]
geometry_label_offsets={47:(7,8),29:(7,8),23:(-8,-13),49:(7,-12),50:(-9,9)}
for r in top.index:
    x,y=lead_distances[r],lead_angles[r]
    ax.scatter(x,y,s=39,color=cols[r],ec="white",lw=.55,zorder=3)
    dx,dy=geometry_label_offsets[r]
    ax.annotate(rlabels[r],(x,y),xytext=(dx,dy),textcoords="offset points",
                ha="left" if dx>0 else "right",va="bottom" if dy>0 else "top",
                arrowprops=dict(arrowstyle="-",color=cols[r],lw=.55),zorder=4)
ax.set(xlim=(lead_distances.min()-.008,lead_distances.max()+.012),
       ylim=(lead_angles.min()-.7,lead_angles.max()+.7))
labels(ax,"Shortest C–O$_{s}$ distance (Å)","O–C–O angle (°)");grid(ax)
ax=tag(f.add_subplot(g[2,1]),"e","Bare and functionalized electronic selectivity")
control={c["prefix"]:c for c in read_json(REV/"manuscript_revision/revision_control_provenance.json")["rows"]}
validation=read_json(ROOT/"v6_option1_reviewer_validation/option1_validation_summary.json")
afm47=validation["suite_b_afm_cr2o3"]["afm_toten_kJ"]["ddE_kJ"]
ys=np.arange(len(top))
bare=[control["bare_cr2o3_afm" if r==47 else "bare_zno" if r in (29,23) else "bare_zro2"]["ddE_kJ_mol"] for r in top.index]
mod=[afm47 if r==47 else d.loc[r,"ddE_Selectivity_Stage4_kJ"] for r in top.index]
ax.barh(ys-.18,bare,.32,color="#A0AAB5",label="Bare support")
ax.barh(ys+.18,mod,.32,color=accent,label="Functionalized")
ax.set_yticks(ys,["R47 (AFM init.)","R29","R23","R49","R50"]);ax.invert_yaxis();ax.set_xlabel("Electronic ΔΔE (kJ mol⁻¹)");grid(ax,"x");legend(ax,2)
save(f,"5",["n = 5 baseline leads. R23 uses the relaxed H₂O geometry obtained after saddle escape. R47 is FM in (a–d) and AFM-initialized in (e).","(a) Metallic ball-and-stick views of the DFT-relaxed local neighbourhoods. Nitrogen is blue, oxygen is red and amber outlines identify adsorbate atoms. (b) Calculated free energies use separate host + gas references and are connected only as visual guides. (c) Site-matched RRHO at 400 ppm, capped at 500 K. (d) Directly labelled DFT geometries: O–C–O angle versus the shortest carbonate-carbon to host-oxygen distance, C–Oₛ. Free energies appear in (b); enthalpies remain in the source thermochemistry table and Figure 7d. (e) Electronic ΔΔE for common terraces, paired by the relevant treatment for Cr₂O₃."])


# Figure 6. Recover every requested interatomic channel present in COOPCAR.
lobster=REV/"lobster_top5_prerequisites_20261130"
bond_types=["Cads–Osurf","C–Oads 1","C–Oads 2","M–Oads 1","M–Oads 2"]
bond_colors=["#1F77B4","#D62728","#2CA02C","#9467BD","#FF7F0E"]
def atom_label(atoms,i): return f"{atoms[i].symbol}{i+1}"
def coops(rank):
    branch="cohp_band_repair/cohp_band_repair" if rank in [47,49,50] else "lobster_6.0.0_compact/lobster_6.0.0"
    folder=lobster/"results"/branch/f"rank_{rank:02}_co2_static"
    geometry=folder/"POSCAR"
    if not geometry.is_file():geometry=lobster/"decks"/folder.name/"POSCAR"
    atoms=read(geometry)
    txt=(folder/"COOPCAR.lobster").read_text().splitlines()
    nb,ns,ne=map(int,txt[1].split()[:3]);v=np.loadtxt(txt[2+nb:2+nb+ne])
    spin=v[:,1::2].reshape(ne,ns,nb)
    assert np.allclose(spin[:,:,0],spin[:,:,1:].mean(axis=2),atol=1.1e-5)
    e=v[:,0]
    available={}
    for j,ln in enumerate(txt[3:nb+2],1):
        a,b,dist=re.fullmatch(r"No\.\d+:([A-z]+\d+)->([A-z]+\d+)\(([^)]+)\)",ln).groups()
        i,k=[int(re.search(r"\d+",x)[0])-1 for x in (a,b)]
        assert abs(atoms.get_distance(i,k,mic=True)-float(dist))<.008
        available[frozenset((i,k))]=(spin[:,:,j],float(dist))
    oxy=[i for i,a in enumerate(atoms) if a.symbol=="O"][-2:]
    carbon_candidates=[i for i,a in enumerate(atoms) if a.symbol=="C" and all(frozenset((i,k)) in available for k in oxy)]
    assert len(carbon_candidates)==1
    carbon=carbon_candidates[0]
    surface=[i for i,a in enumerate(atoms) if a.symbol=="O" and i not in oxy and frozenset((i,carbon)) in available]
    assert len(surface)==1
    keys=[frozenset((carbon,k)) for k in surface+oxy]
    metals=[]
    for i in oxy:
        best=sorted([(available[frozenset((i,j))][1],j) for j,a in enumerate(atoms) if a.symbol in ["Cr","Zn","Zr"] and frozenset((i,j)) in available])
        metals.append(best[0][1] if best else None)
    keys.extend(frozenset((i,j)) if j is not None else None for i,j in zip(oxy,metals))
    values={}
    fermi={}
    for ln in (folder/"ICOOPLIST.lobster").read_text().splitlines():
        fields=ln.split()
        if fields and fields[0].isdigit():
            k=frozenset(int(re.search(r"\d+",x)[0])-1 for x in fields[1:3])
            fermi[k]=sum(float(x) for x in fields[-ns:])
    for typ,key in zip(bond_types,keys):
        if key in available:
            values[typ]=(available[key][0],fermi[key],key,available[key][1])
    return e,values,atoms,[carbon,*oxy],metals,folder

bond_data={r:coops(r) for r in top.index}
bond_rows=[]
for r,(e,rows,atoms,sites,metal,folder) in bond_data.items():
    for kind,(spin,integrated,key,distance) in rows.items():
        y=spin.sum(axis=1)
        ee=np.r_[e[e<0],0]
        v=np.r_[y[e<0],np.interp(0,e,y)]
        total=trapezoid(np.abs(v),ee)
        bond_rows.append([r,kind,"–".join(atom_label(atoms,k) for k in sorted(key)),distance,integrated,trapezoid(np.maximum(-v,0),ee)/total])
bonds=pd.DataFrame(bond_rows,columns=["Rank","Bond_type","Pair","Distance_A","ICOOP_EF","Negative_overlap_fraction_Emin_to_EF"])
bonds.to_csv(DATA/"bond_resolved_coop.csv",index=False)
f,g=canvas("6","Electronic bonding and antibonding in the five leads",3,6,ratios=[1,1,1.08],h=24.8)
box=g[:2,:].subgridspec(2,3,hspace=.61,wspace=.57)
max_coop=np.ceil(max(np.max(np.abs(spin[(e>=-8)&(e<=3)].sum(axis=1))) for e,rows,*_ in bond_data.values() for spin,*_ in rows.values())*1.08*10)/10
for i,(r,(e,rows,*_)) in enumerate(bond_data.items()):
    ax=tag(f.add_subplot(box[i//3,i%3]),"a",rlabels[r])
    ax.axvspan(-max_coop,0,fc="#E9F2FA")
    ax.axvspan(0,max_coop,fc="#FDF0EC")
    ax.axvline(0,c="#8C8C8C",lw=.65)
    ax.axhline(0,c=gray,ls="--",lw=.7)
    for kind,col in zip(bond_types,bond_colors):
        if kind in rows:
            ax.plot(rows[kind][0].sum(axis=1),e,c=col,ls="--" if kind.startswith("M–") else "-")
    ax.set(xlim=(-max_coop,max_coop),ylim=(-8,3))
    labels(ax,"Spin-summed COOP","E − E_F (eV)")
    ax.text(.022,.964,"Antibonding",transform=ax.transAxes,va="top")
    ax.text(.974,.964,"Bonding",transform=ax.transAxes,ha="right",va="top")
ax=tag(f.add_subplot(box[1,2]),"a","R47 FM: spin-resolved Cr–O")
e,rows,*_=bond_data[47]
for kind,col in zip(bond_types,bond_colors):
    if kind.startswith("M–") and kind in rows:
        st=rows[kind][0];assert st.shape[1]==2
        ax.plot(st[:,0],e,c=col)
        ax.plot(st[:,1],e,c=col,ls="--")
ax.axhline(0,c=gray,ls=":",lw=.7);ax.axvline(0,c=gray,lw=.6)
ax.set(xlim=(-max_coop*.65,max_coop*.65),ylim=(-8,3));labels(ax,"Spin-resolved COOP","E − E_F (eV)")
ax.legend(handles=[Line2D([],[],c=ink,label="Spin up"),Line2D([],[],c=ink,ls="--",label="Spin down")],
          loc="upper center",bbox_to_anchor=(.5,-.25),ncol=2,frameon=False)
for i,(column,title,ylabel) in enumerate([("ICOOP_EF","Integrated COOP at E_F","ICOOP"),("Negative_overlap_fraction_Emin_to_EF","Occupied negative overlap","Negative overlap share")]):
    ax=tag(f.add_subplot(g[2,i*2:(i+1)*2]),"bc"[i],title)
    for j,(kind,c) in enumerate(zip(bond_types,bond_colors)):
        for k,r in enumerate(top.index):
            match=bonds[(bonds.Rank==r)&(bonds.Bond_type==kind)]
            if len(match):ax.bar(k+(j-2)*.145,match[column].iloc[0],.128,color=c)
    ax.set_xticks(range(5),[f"R{r}" for r in top.index]);labels(ax,"Candidate",ylabel)
    ax.axhline(0,c=gray,lw=.64);grid(ax,"y")
blank(f.add_subplot(g[2,4:]),"d","Water and gas references","No H₂O COOP or isolated CO₂\nCOOP reference in the archive.")
f.legend(handles=[Line2D([],[],c=c,ls="--" if label.startswith("M–") else "-",label=label) for label,c in zip(bond_types,bond_colors)],
         loc="center",bbox_to_anchor=(.52,.052),ncol=5,frameon=False)
missing_text=", ".join(f"R{r}: "+"/".join(t for t in bond_types if t not in z[1]) for r,z in bond_data.items() if len(z[1])<5)
save(f,"6",["n = 5 baseline CO₂ structures; R47 is FM. Gas-phase, H₂O and AFM COOP are unavailable in the archived projections.","(a) Color identifies bond type and background tint identifies the sign; y = E − E_F. All available requested channels are displayed. Missing channels: "+(missing_text or "none")+". (b) Spin-summed ICOOPLIST values. (c) Integral of negative part divided by integral of absolute COOP over the recorded occupied energy grid. This is an overlap descriptor, not an electron occupancy. (d) Water/gas projection gaps. The all-50 bond-resolved matrix and matched charge-density-difference isosurfaces are unavailable."])

# R47 DOS and local magnetic moments use separate source calculations.
def vasp_pdos(folder,select):
    p=folder/"CONTCAR"
    if not p.exists() or p.stat().st_size==0:p=folder/"POSCAR"
    atoms=read(p)
    lines=(folder/"DOSCAR").read_text(errors="replace").splitlines()
    n=int(lines[5].split()[2]); ef=float(lines[5].split()[3]); ns=2 if len(lines[6].split())==5 else 1
    e=np.loadtxt(lines[6:6+n])[:,0]-ef
    accum={}
    for key,sites,orb in select(atoms):
        values=np.zeros((n,ns))
        for i in sites:
            start=6+n+i*(n+1)+1
            arr=np.loadtxt(lines[start:start+n])[:,1:].reshape(n,-1,ns)
            values+=arr[:,orb,:].sum(axis=1)
        accum[key]=values
    return e,accum,ns
def local_moments(path,n):
    raw=path.read_text(errors="replace")
    block=raw.rsplit("magnetization (x)",1)[-1]
    ans=[]
    for ln in block.splitlines()[:n+15]:
        v=ln.split()
        if len(v)==5 and v[0].isdigit():ans.append(float(v[-1]))
    return ans[:n]
def fm_folder(r):
    return ROOT/"v6_top50_stage5b_pdos_bader_results"/f"Rank_{r:02}_{d.loc[r,'System_ID']}"/"co2_pdos"
def cr_select(atoms):
    return [("Cr d",[i for i,a in enumerate(atoms) if a.symbol=="Cr"],slice(4,9))]
fm_e,fm_pdos,fm_spin=vasp_pdos(fm_folder(47),cr_select)
afm_folder=REV/"results/r47_afm_pdos_co2"
afm_e,afm_pdos,afm_spin=vasp_pdos(afm_folder,cr_select)
assert fm_spin==afm_spin==2
fm_m=local_moments(fm_folder(47)/"OUTCAR",12)
afm_m=local_moments(afm_folder/"OUTCAR",12)
assert len(fm_m)==len(afm_m)==12

floors=pd.read_csv(AUDIT/"frequency_floor_by_candidate.csv")
ks=pd.read_csv(AUDIT/"hessian_subspace_by_candidate.csv")
k3=ks[ks.k_host.eq(3)].set_index("Rank").ddG
kspan=ks[ks.Rank.isin(k3.index)].apply(lambda row:row.ddG-k3[row.Rank],axis=1)
s50=floors[floors.floor_cm1.eq(50)].set_index("Rank").ddG
floor_delta=floors.apply(lambda row:row.ddG-s50[row.Rank],axis=1)
a=validation["suite_a_saddle_escape"];hm=validation["suite_b_afm_cr2o3"]
r29_ctrl=read_json(REV/"remaining_completion_20261130/R29_completed_numerical_controls.json")
vac_data=[(k,rec["delta_vac6_minus_orig_kJ"]["ddE_kJ"]) for k,rec in validation["suite_c_vacuum_6A"].items()]
proj_data=[(k,rec["delta_lrealF_minus_auto_kJ"]["ddE_kJ"]) for k,rec in validation["suite_d_lreal_false"].items()]

f,g=canvas("7","Robustness and selectivity–enthalpy trade-offs",3,4,ratios=[1,1,1],h=25.5)
row1=g[0,:].subgridspec(1,2,wspace=.70)
ax=tag(f.add_subplot(row1[0,0]),"a","Selectivity ranks across archived frequency floors")
floor_checks=floors[floors.Rank.isin(hit.index)].copy()
floor_checks["meets_DAC_criteria"]=(floor_checks.dG_CO2<0)&(floor_checks.ddG<0)
floor_checks["selectivity_rank"]=floor_checks.groupby("floor_cm1").ddG.rank(method="min").astype(int)
rank_grid=floor_checks.pivot(index="Rank",columns="floor_cm1",values="selectivity_rank").loc[hit.index]
assert rank_grid.shape==(15,4) and rank_grid.notna().all().all()
floor_checks[["Rank","floor_cm1","k_host","dG_CO2","dG_H2O","ddG","meets_DAC_criteria","selectivity_rank"]].to_csv(
    DATA/"archived_frequency_floor_ranks.csv",index=False)
im=ax.imshow(rank_grid,cmap=thermal_map,aspect="auto",interpolation="nearest",vmin=1,vmax=len(hit))
ax.set_yticks(range(len(hit)),[f"R{r:02}" for r in hit.index])
ax.set_xticks(range(len(rank_grid.columns)),rank_grid.columns)
for (row,col),value in np.ndenumerate(rank_grid.to_numpy()):
    r,g0,b,_=thermal_map((value-1)/(len(hit)-1))
    color="black" if .213*r+.715*g0+.072*b>.57 else "white"
    ax.text(col,row,str(value),ha="center",va="center",color=color)
labels(ax,"Real-mode frequency floor (cm⁻¹)","Baseline DAC candidate")
f.colorbar(im,ax=ax,pad=.025,ticks=[1,5,10,15]).set_label("Rank by ΔΔG")
ax=tag(f.add_subplot(row1[0,1]),"b","Sensitivity to calculation protocol")
tests=[
    ("R23 H₂O saddle escape",a["post_fix_plus_branch"]["ads_kJ"]["ddE_kJ"]-a["pre_fix"]["ads_kJ"]["ddE_kJ"],"#D95F41"),
    ("R47 AFM init. vs FM",hm["delta_AFM_minus_FM_toten_kJ"]["ddE_kJ"],"#D95F41"),
    ("Vacuum expansion",max(v for k,v in vac_data),"#D95F41"),
    ("Reciprocal projectors",max(v for k,v in proj_data),"#D95F41"),
]
for i,(name,value,c) in enumerate(tests):ax.barh(i,value,.52,color=c)
for i,s in enumerate([kspan,floor_delta],len(tests)):
    low,high=float(s.min()),float(s.max())
    ax.barh(i,high-low,.52,left=low,color=accent)
ax.axvline(0,c=gray,lw=.7)
ax.set_yticks(range(len(tests)+2),[scientific_text(test[0]) for test in tests]+["Matched Hessian k range","Real-mode floor range"])
ax.invert_yaxis();ax.set_xlabel("Selectivity shift (kJ mol⁻¹)");grid(ax,"x")
ax.legend(handles=[Rectangle((0,0),1,1,fc="#D95F41",label="Electronic ΔΔE"),Rectangle((0,0),1,1,fc=accent,label="DAC ΔΔG")],
          loc="upper center",bbox_to_anchor=(.5,-.25),frameon=False,ncol=2)
ax=tag(f.add_subplot(g[1,:2]),"c","R47 Cr d spin-projected DOS")
for e,y,col,label in [(fm_e,fm_pdos["Cr d"],red,"FM baseline"),(afm_e,afm_pdos["Cr d"],accent,"AFM-initialized")]:
    ax.plot(e,y[:,0],c=col,label=label);ax.plot(e,-y[:,1],c=col,ls="--")
ax.axvline(0,c=gray,lw=.75,ls=":");ax.axhline(0,c=gray,lw=.65);ax.set_xlim(-8,3)
labels(ax,"E − E_F (eV)","Cr d PDOS (states eV⁻¹)");grid(ax,"x");legend(ax,2)
ax=tag(f.add_subplot(g[1,2:]),"c","R47 local Cr moments")
xx=np.arange(1,13)
ax.bar(xx-.17,fm_m,.32,color=red,label="FM baseline");ax.bar(xx+.17,afm_m,.32,color=accent,label="AFM-initialized")
ax.axhline(0,c=gray,lw=.68);ax.set_xticks(xx)
labels(ax,"Cr atom index","Local moment (μB)");grid(ax,"y");legend(ax,2)
ax=tag(f.add_subplot(g[2,:3]),"d","Selectivity–enthalpy Pareto comparison")
pareto=hit[["System_ID","dH_CO2","ddG_DAC"]].copy()
pareto["abs_dH_CO2"]=pareto.dH_CO2.abs()
x=pareto.abs_dH_CO2.to_numpy();y=pareto.ddG_DAC.to_numpy()
pareto["nondominated"]=[not np.any((x<=xi)&(y<=yi)&((x<xi)|(y<yi))) for xi,yi in zip(x,y)]
pareto.to_csv(DATA/"nominal_dac_pareto.csv")
for nondominated,marker,color,label in [
    (False,"o","#A0AAB5","Dominated candidate"),
    (True,"D",accent,"Nominal Pareto set"),
]:
    subset=pareto[pareto.nondominated.eq(nondominated)]
    ax.scatter(subset.abs_dH_CO2,subset.ddG_DAC,marker=marker,c=color,s=29,ec="white",lw=.45,label=label,zorder=3)
pareto_label_offsets={3:(5,-8),9:(5,5),12:(-15,1),36:(7,7),47:(-9,7),49:(5,-8),50:(0,-12)}
for r,row in pareto.loc[pareto.nondominated].iterrows():
    dx,dy=pareto_label_offsets.get(r,(5,5))
    ax.annotate(f"R{r:02}",(row.abs_dH_CO2,row.ddG_DAC),xytext=(dx,dy),
                textcoords="offset points",ha="right" if dx<0 else "left" if dx>0 else "center",
                va="bottom" if dy>=0 else "top",
                arrowprops={"arrowstyle":"-","color":gray,"lw":.45} if abs(dx)>7 or abs(dy)>7 else None)
labels(ax,"|CO₂ ΔH| (kJ mol⁻¹)","ΔΔG (kJ mol⁻¹)");grid(ax);legend(ax,1)
blank(f.add_subplot(g[2,3]),"e","Functional cross-check","Matched alternative-\nfunctional DFT required.")
save(f,"7",["n = 15 baseline DAC candidates in (a,d); two R47 electronic branches in (c).",'(a) Ranks are computed from archived matched Hessian free energies at 25, 50, 75 and 100 cm⁻¹. The matched subspace uses up to three host atoms. R03 has two shared host atoms. More negative ΔΔG ranks first within the fixed set of 15 baseline candidates. All 15 meet both DAC criteria at every tested floor. (b) Signed electronic shifts and free-energy sensitivity ranges. (c) Cr d PDOS and local moments for the archived FM and AFM-initialized branches. (d) The nominal Pareto set minimizes |ΔH(CO₂)| and ΔΔG among the 15 DAC candidates. No calibrated joint error model is available.'])


# Figure S1. Protocol checks and a capped temperature–humidity window.
thermo=read_json(ROOT/"v6_stage5_vib_dac_free_energies.json")["systems"]
raw={int(re.search(r"Rank_(\d+)",x["System"])[1]):x for x in thermo}
assert len(raw)==50
f,g=canvas("S1","Numerical and thermochemical checks",3,3,h=27.0)
ax=tag(f.add_subplot(g[0,0]),"a","Raw versus site-matched Hessians")
x=[raw[r]["raw_vasp_unmatched"]["ddG_sel_DAC_kJ"] for r in d.index]
y=[raw[r]["matched_k3"]["ddG_sel_DAC_kJ"] for r in d.index]
ax.scatter(x,y,c="#915D38",s=19)
ax.scatter(x[2],y[2],s=37,marker="D",c=red);ax.annotate("R03",(x[2],y[2]),xytext=(-22,8),textcoords="offset points")
lim=[min(x+y)-5,max(x+y)+10]
ax.plot(lim,lim,c=gray,ls="--",lw=.7);ax.set_xlim(lim)
labels(ax,"Raw ΔΔG (kJ mol⁻¹)","Matched ΔΔG (kJ mol⁻¹)");grid(ax)
ax=tag(f.add_subplot(g[0,1]),"b","Sensitivity to matched host subspace")
for r,s in ks[ks.Rank.isin(k3.index)].groupby("Rank"):
    ax.plot(s.k_host,s.ddG-k3[r],c=red if r==3 else "#FF7F0E",lw=1 if r==3 else .5,alpha=.85 if r==3 else .42)
ax.axhline(0,c=gray,ls="--",lw=.7)
labels(ax,"Matched host atoms k","ΔΔG shift vs k = 3 (kJ mol⁻¹)");grid(ax)
ax=tag(f.add_subplot(g[0,2]),"c","Sensitivity to soft-mode floor")
for r,s in floors.groupby("Rank"):
    ax.plot(s.floor_cm1,s.ddG-s50[r],c=red if s.imaginary_modes_present.iloc[0] else "#9467BD",lw=.72,alpha=.68)
ax.axhline(0,c=gray,ls="--",lw=.7);ax.set_xticks(sorted(floors.floor_cm1.unique()))
labels(ax,"Real-mode floor (cm⁻¹)","ΔΔG shift (kJ mol⁻¹)");grid(ax)
ax=tag(f.add_subplot(g[1,0]),"d","Zero-point corrections")
xx=d.dZPE_CO2;yy=d.dZPE_H2O;lim=[min(xx.min(),yy.min())-1,max(xx.max(),yy.max())+1]
ax.scatter(xx,yy,s=22,c=accent,ec="white",lw=.4);ax.plot(lim,lim,ls="--",color=gray,lw=.75)
labels(ax,"CO₂ ΔZPE (kJ mol⁻¹)","H₂O ΔZPE (kJ mol⁻¹)");grid(ax)
ax=tag(f.add_subplot(g[1,1]),"e","Projected imaginary-mode counts")
mode=floors[floors.floor_cm1.eq(50)].sort_values("Rank").set_index("Rank")
bottom=np.zeros(len(mode))
for key,c,lab in [("host","#2CA02C","Host"),("co2","#1F77B4","CO₂"),("h2o","#D62728","H₂O")]:
    v=mode[f"{key}_imaginary_count"].to_numpy()
    ax.bar(mode.index,v,bottom=bottom,color=c,width=.9,label=lab);bottom+=v
ax.set_xticks([1,10,20,30,40,50]);labels(ax,"Triplet ID number","Count");grid(ax,"y");legend(ax,3)
ax=tag(f.add_subplot(g[1,2]),"f","Numerical convergence")
checks=[(k.replace("Rank_","R")+" vac.",v) for k,v in vac_data]+[(k.replace("Rank_","R")+" PAW",v) for k,v in proj_data]+[
    ("R29 600 eV",r29_ctrl[1]["ddE_kJ_mol"]-r29_ctrl[0]["ddE_kJ_mol"]),("R29 k mesh",r29_ctrl[2]["ddE_kJ_mol"]-r29_ctrl[0]["ddE_kJ_mol"])]
ax.barh(np.arange(len(checks)),[v for _,v in checks],color="#915D38")
ax.set_yticks(np.arange(len(checks)),[k for k,_ in checks]);ax.invert_yaxis();ax.set_xlabel("Electronic ΔΔE shift (kJ mol⁻¹)");grid(ax,"x")
ax=tag(f.add_subplot(g[2,:1]),"g","Projected adsorbate vibrations")
wn=np.linspace(100,3800,900)
for i,r in enumerate(top.index):
    freq=np.asarray(hess[r]["f_co2"])
    spectrum=np.exp(-.5*((wn[:,None]-freq[None,:])/17)**2).sum(axis=1)
    ax.plot(wn,spectrum/max(spectrum)*.81+i,c=cols[r],lw=.9,label=rlabels[r])
ax.set_yticks(np.arange(5),[rlabels[r] for r in top.index]);labels(ax,"Wavenumber (cm⁻¹)","Normalized mode density (offset)");grid(ax,"x")
ax=tag(f.add_subplot(g[2,1:]),"h","ZnO/DBN conditions at 400 ppm CO₂")
tg=np.linspace(275,400,36);rhv=np.linspace(10,90,28)
gg=np.asarray([adsorption(t,.0004,"co2",29) for t in tg])
def water_pressure(t,rh):
    C=t-273.15
    return np.exp((18.678-C/234.5)*(C/(257.14+C)))*.0061121*rh/100
zz=np.asarray([[g-adsorption(t,water_pressure(t,rh),"h2o",29) for t,g in zip(tg,gg)] for rh in rhv])
cf=ax.contourf(tg,rhv,zz,levels=np.linspace(-55,0,12),extend="both",cmap=thermal_map)
if gg.min()<=0<=gg.max():ax.axvline(np.interp(0,gg,tg),color=ink,ls="--",lw=.9)
ax.scatter(298.15,50,c="white",ec=ink,s=33)
labels(ax,"Temperature (K)","Relative humidity (%)");f.colorbar(cf,ax=ax,pad=.02).set_label("ΔΔG (kJ mol⁻¹)")
save(f,"S1",["n = 50 for paired baseline thermochemistry and mode checks; five CO₂ states in (g), one R29 case in (h).","(a) R03 is the unmatched-Hessian outlier. (b) Triplets with a k = 3 reference. (c,e) The 50 cm⁻¹ setting applies to real retained modes; imaginary counts remain explicit. (f) Archive controls quantify vacuum, projectors, cutoff and k-mesh effects. A matched slab-thickness convergence series was not found. (g) Gaussian-smoothed projected normal-mode density, not an IR calculation. (h) RRHO and ideal-gas T–RH map at 400 ppm. The white point marks 298.15 K and 50% RH. At fixed temperature the ideal-gas RH term shifts all ΔΔG values by the same amount."])

# Figure S2. Five lead PDOS, descriptors, library and all-triplet energies.
from v6_core_library import build_v6_modifiers
fig=plt.figure(figsize=(28/2.54,54/2.54))
fig.text(.075,.975,"FIGURE S2    Electronic descriptors and screened library",fontsize=13,weight="bold",va="top")
fig.add_artist(Line2D([.075,.96],[.953,.953],transform=fig.transFigure,c="#BFC4CA",lw=.7))
gs=fig.add_gridspec(6,6,left=.082,right=.965,bottom=.037,top=.93,height_ratios=[1,.9,.74,1.67,.91,1.97],hspace=.62,wspace=.40)
def ads_pdos(atoms):
    carbon=[i for i,a in enumerate(atoms) if a.symbol=="C"][-1:]
    oxygen=[i for i,a in enumerate(atoms) if a.symbol=="O"][-2:]
    metals=[i for i,a in enumerate(atoms) if a.symbol in ["Zn","Zr","Cr"]]
    close=sorted(metals,key=lambda i:min(atoms.get_distance(i,j,mic=True) for j in oxygen))[:2]
    return [("C p",carbon,slice(1,4)),("O p",oxygen,slice(1,4)),("Metal d",close,slice(4,9))]
top_pdos={r:vasp_pdos(fm_folder(r),ads_pdos) for r in top.index}
pg=gs[0,:].subgridspec(1,5,wspace=.38)
for j,(r,(e,series,ns)) in enumerate(top_pdos.items()):
    ax=tag(fig.add_subplot(pg[0,j]),"a",rlabels[r])
    for (name,v),c in zip(series.items(),["#1F77B4","#FF7F0E","#2CA02C"]):
        ax.plot(e,v[:,0],c=c,label=name)
        if ns==2:ax.plot(e,-v[:,1],c=c,ls="--")
    ax.axvline(0,c=gray,ls=":",lw=.65);ax.axhline(0,c=gray,lw=.55);ax.set_xlim(-8,3)
    ax.set_xlabel("E − E_F (eV)")
    if j==0:ax.set_ylabel("PDOS (states eV⁻¹)")
fig.legend(handles=[Line2D([],[],c=c,label=n) for n,c in zip(["Carbon p","Adsorbate oxygen p","Two nearest metal d sites"],["#1F77B4","#FF7F0E","#2CA02C"])],
           loc="center",bbox_to_anchor=(.5,.817),ncol=3,frameon=False)

def carbon_oxygen(atoms):
    return [("Adsorbate p",[i for i,a in enumerate(atoms) if a.symbol=="C"][-1:]+[i for i,a in enumerate(atoms) if a.symbol=="O"][-2:],slice(1,4))]
def ef_value(folder):
    with (folder/"DOSCAR").open() as handle:
        for _ in range(5):next(handle)
        return float(next(handle).split()[3])
desc=[]
for r in d.index:
    if r in top_pdos:
        e,y,ns=top_pdos[r]
        v=(y["C p"]+y["O p"]).sum(axis=1)
    else:
        e,y,ns=vasp_pdos(fm_folder(r),carbon_oxygen)
        v=y["Adsorbate p"].sum(axis=1)
    inside=(e>=-10)&(e<=0)
    center=trapezoid(e[inside]*v[inside],e[inside])/trapezoid(v[inside],e[inside])
    ef=ef_value(fm_folder(r))-ef_value(fm_folder(r).with_name("host_pdos"))
    desc.append((r,center,ef))
desc=pd.DataFrame(desc,columns=["Rank","occupied_adsorbate_p_centroid_eV","CO2_minus_host_Fermi_shift_eV"]).set_index("Rank")
desc.to_csv(DATA/"electronic_descriptors.csv")
ax=tag(fig.add_subplot(gs[1,:2]),"b","Bader charge and binding")
motif_points(ax,"q_CO2_e","dE_CO2_Stage4_kJ")
labels(ax,"Net CO₂ charge (e)","CO₂ ΔE (kJ mol⁻¹)");grid(ax)
ax=tag(fig.add_subplot(gs[1,2:4]),"b","Occupied adsorbate p center")
ax.scatter(desc.iloc[:,0],d.dE_CO2_Stage4_kJ,c="#1F77B4",s=19)
labels(ax,"Adsorbate ε_p (eV)","CO₂ ΔE (kJ mol⁻¹)");grid(ax)
ax=tag(fig.add_subplot(gs[1,4:]),"b","Adsorption Fermi-level shift")
ax.scatter(desc.iloc[:,1],d.dE_CO2_Stage4_kJ,c=accent,s=19)
labels(ax,"CO₂ minus host E_F (eV)","CO₂ ΔE (kJ mol⁻¹)");grid(ax)
ax=tag(fig.add_subplot(gs[2,:3]),"c","Geometric activation")
motif_points(ax,"angle_OCO_deg","delta_dCO_A")
labels(ax,"O–C–O angle (°)","C–O elongation (Å)");grid(ax);legend(ax,2,columnspacing=.5,handletextpad=.2)
ax=tag(fig.add_subplot(gs[2,3:]),"d","Electronic-to-free-energy scaling")
x=clean.dE_CO2_Stage4_kJ;y=clean.dG_CO2
fit=np.polyfit(x,y,1);xx=np.array([x.min(),x.max()])
ax.scatter(x,y,s=20,color=accent);ax.plot(xx,np.polyval(fit,xx),c=ink,ls="--")
ax.text(.04,.94,f"Clean subset  ·  slope {fit[0]:.2f}",transform=ax.transAxes,va="top")
labels(ax,"CO₂ ΔE (kJ mol⁻¹)","CO₂ ΔG (kJ mol⁻¹)");grid(ax)
correlation_columns={
    "dE_CO2_Stage4_kJ":"CO₂ ΔE",
    "dG_CO2":"CO₂ ΔG",
    "ddG_DAC":"DAC ΔΔG",
    "q_CO2_e":"CO₂ charge",
    "angle_OCO_deg":"O–C–O angle",
    "delta_dCO_A":"C–O elongation",
    "occupied_adsorbate_p_centroid_eV":"p centroid",
    "CO2_minus_host_Fermi_shift_eV":"Fermi shift",
}
correlation_inputs=clean.join(desc)[list(correlation_columns)].dropna()
correlation_names=list(correlation_columns.values())
correlation_inputs.columns=correlation_names
correlation=correlation_inputs.corr(method="spearman")
correlation.to_csv(DATA/"spearman_descriptor_correlations.csv")
ax=tag(fig.add_subplot(gs[4,:]),"h","Spearman correlations between descriptors and adsorption")
im=ax.imshow(correlation,aspect="auto",cmap=thermal_map,vmin=-1,vmax=1)
tick_labels=[scientific_text(value) for value in correlation_names]
ax.set_xticks(range(len(tick_labels)),tick_labels,rotation=35,ha="right",rotation_mode="anchor")
ax.set_yticks(range(len(tick_labels)),tick_labels)
for (row,col),value in np.ndenumerate(correlation.to_numpy()):
    r,g,b,_=thermal_map((value+1)/2)
    color="black" if .213*r+.715*g+.072*b > .57 else "white"
    ax.text(col,row,f"{value:.2f}",ha="center",va="center",color=color)
fig.colorbar(im,ax=ax,pad=.02).set_label("Spearman ρ")
region=gs[3,:].get_position(fig)
title_height=region.y1+.012
fig.text(region.x0,title_height,"(e)  The 50 modifier identities",weight="bold")
panel_boxes["S2e"]=("S2",region,title_height+.006)
library=sorted(build_v6_modifiers().items())
assert len(library)==50
gallery=gs[3,:].subgridspec(5,10,wspace=.095,hspace=.43)
controls={"F01_Bare":"Bare","F02_M-OH":"OH","F03_M-H2O":"H₂O"}
for index,(name,modifier) in enumerate(library):
    ax=fig.add_subplot(gallery[index//10,index%10])
    code=name.split("_")[0]
    ax.set_title(code+f" · {controls[name]}" if name in controls else code,pad=1)
    ax.axis("off")
    parts=[atoms for atoms in (modifier["mol"],modifier["mol2"]) if atoms is not None]
    if not parts:
        ax.text(.5,.49,"Bare surface",ha="center",va="center",transform=ax.transAxes)
        continue
    coords,symbols,bonds=project_modifier(parts)
    render_metallic(ax,coords,symbols,list(range(len(symbols))),bonds,size=.91,stick=.41)
    x,y=coords[:,:2].T
    ax.set(xlim=(x.min()-.56,x.max()+.56),ylim=(y.min()-.53,y.max()+.53),aspect="equal")
gg=gs[4,:].subgridspec(1,6,wspace=.40)
for j,name in enumerate(names):
    ax=tag(fig.add_subplot(gg[0,j]),"f",name.replace(" consensus",""))
    xy=np.r_[DFT[:,0],pred[name][:,0]];ll=[xy.min()-10,xy.max()+10]
    ax.scatter(DFT[:,0],pred[name][:,0],s=11,c=colors[name])
    ax.plot(ll,ll,c=gray,lw=.6,ls="--");ax.set(xlim=ll,ylim=ll,xticks=[-150,-75,0],yticks=[-150,-75,0])
    ax.set_xlabel("DFT CO₂ ΔE")
    if j==0:ax.set_ylabel("Predicted CO₂ ΔE")
d[["Rank","System_ID","co2_class","dE_CO2_Stage4_kJ","dE_H2O_Stage4_kJ","dG_CO2","dG_H2O","ddG_DAC","Clean_Hamiltonian"]].join(desc).to_csv(DATA/"full_50_triplets.csv",index=False)
save(fig,"S2",["n = 50 triplets in (b,c), 50 modifiers in (e), and "+str(len(correlation_inputs))+" complete protocol-controlled cases in (h).","(a) Spin up/down shown for spin-polarized trials, with down mirrored. Other leads have one spin-degenerate DOS. (b) Bader charge, occupied adsorbate p centroid over −10 to 0 eV and adsorbed minus host Fermi energy. (c) Fitted geometry descriptors retain the three flagged cases. (d) Protocol-controlled linear fit. (e) Metallic ball-and-stick views of the archived modifier-builder conformers. F01 denotes the bare-surface control. F02 and F03 show the documented hydroxyl and water starting geometries. Cooperative pairs show both fragments. (f) Per-model electronic CO₂ parity in kJ mol⁻¹. Full-precision values and IDs remain in data/full_50_triplets.csv."])
incomplete=[
    ("2h","Original checkpoint / matched single points","The exact archived model checkpoint needed for fixed-geometry comparisons was not found locally."),
    ("6a","Gas CO₂ reference and second M–O channel","No gas COOP. The per-lead missing metal–oxygen projections are listed in the caption and retained as missing in the CSV."),
    ("6c","All-50 ICOHP versus binding","No all-50 LOBSTER analysis. The five-lead occupied negative-overlap descriptor is available in bond_resolved_coop.csv."),
    ("6d / 6e","H₂O and charge-density-difference maps","No matching water COOP or charge-density-difference isosurfaces were located."),
    ("6 R47","AFM COOP","FM spin-resolved Cr–O is plotted. AFM-initialized Cr PDOS and local moments are shown in 7c."),
    ("4b / 7a / 7d","Uncertainty and sensitivity","The decision map and Pareto set use baseline values. Rank sensitivity is limited to the four archived frequency floors. The archive does not provide calibrated joint free-energy or enthalpy errors."),
    ("7e","Alternative functional DFT","No comparable r²SCAN/HSE DFT series for the prescribed cohort was located."),
    ("S1f","Matched slab-thickness convergence","Vacuum and projector sensitivities appear in Figure 7b. A matched slab-thickness series was not found."),
]
titles={
    "1":"Screening selection and library","2":"MLIP accuracy and failure modes","3":"Screening recovery and model ablation",
    "4":"Adsorption energetics across the 50 DFT triplets","5":"Five leads: structures and adsorption thermodynamics",
    "6":"Electronic bonding and antibonding in the five leads","7":"Robustness and selectivity–enthalpy trade-offs",
    "S1":"Numerical and thermochemical checks","S2":"Electronic descriptors and screened library",
}
text=["CO₂ ADSORPTION FIGURE DESCRIPTIONS", "=================================", "",
      "Standalone PNGs at 600 dpi. Small panels are 8.5 × 11 cm. Large panels are 17 × 11 cm.",
      "Ticks and in-panel annotations use regular 8 pt Arial. Axis labels use 12 pt Arial and legends use 7 pt Arial.",
      "White backgrounds, neutral guides, and data-specific accent colours follow the Word reference.",
      "Panel titles are listed below. Supporting CSV files are in data. Calculated results trace to archived outputs.",
      "Figures 4b and 7d use archived baseline values. Figure 7a uses four archived frequency-floor recalculations.",
      "Heatmaps use the Inferno thermal scale. Each group occupies at most six slots. The Spearman matrix occupies two.",
      "Metallic ball-and-stick renders use consistent periodic images. Atom colours identify elements.",
      "Bonds in the drawings are displayed by an interatomic distance cutoff. See the calculation captions for quantitative bond evidence.", ""]
published_captions={'2': 'n = 50, with 47- and 46-case sensitivity subsets in (f). (c) Selectivity parity uses retrospective three-model consensus and retains R07, R20, R37 and R46. (d) Markers identify the evaluated reference targets. (e) Signed CO₂ errors and descriptive linear fits show the strong-binding trend. (f) The clean subset excludes R20/R37/R46. The 46-case subset also excludes R07. (g) Archived MLIP and DFT structures for R07 and R20. (i) CO₂ error across supports.', '6': 'Five CO₂ traces use a common energy scale and display all available bond channels. R47 uses the FM branch. A second M–O adsorption channel was unavailable for R49 and R50. (b) Spin-summed integrated COOP values from ICOOPLIST. Gas-phase, H₂O and AFM COOP were unavailable.', 'S1': 'n = 50 for paired baseline thermochemistry and mode checks, five CO₂ states for the projected spectra and one ZnO/DBN case for the temperature–humidity map. (a) R03 is the unmatched-Hessian outlier. (c) The floor applies to retained real modes. (d) Zero-point shifts. (e) Counts of projected imaginary modes. (g) Gaussian-smoothed projected normal-mode density. (h) RRHO and ideal-gas T–RH map at 400 ppm. The white point marks 298.15 K and 50% RH; no legend is needed.', 'S2': 'The Bader-charge and geometry panels retain the 50-triplet context. The modifier gallery shows all 50 library identities. Exact energies and identities are retained in data/full_50_triplets.csv. (h) Spearman’s ρ on {sample} complete protocol-controlled cases, with identical rows for every descriptor pair. Values and full-precision references are provided as CSV.'}
for key,caption in captions.items():
    if key in published_captions:
        caption=[published_captions[key].format(sample=len(correlation_inputs))]
    text += [f"FIGURE {key}   {titles[key]}", f"Files in fig{key}/", "", *(fill(v,width=99) for v in caption), "", *(f"{name}  {description}" for name,description in exports.get(key, [])), ""]
text += ["ARCHIVE AND CALCULATION STATUS", ""]
for panel,requested,status in incomplete:
    text += [f"{panel}   {requested}",fill(status,width=99),""]
if not panel_groups:
    for group,entries in exports.items():
        slot_count=sum(2 if name=="Figure_S2h.png" else 1 for name,_ in entries)
        if slot_count>6:
            raise ValueError(f"Figure {group} occupies {slot_count} slots")
    for group,entries in exports.items():
        kept={name for name,_ in entries}
        for candidate in (OUT/f"fig{group}").glob("Figure_*.png"):
            if candidate.name not in kept:
                candidate.unlink()
    (OUT/"Figure_Descriptions.txt").write_text("\n".join(text),encoding="utf8")
print("Saved",sum(map(len,exports.values())),"standalone PNGs in",OUT,flush=True)
