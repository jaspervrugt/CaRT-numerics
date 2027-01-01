"""Generate provisional plots from completed or partial campaign checkpoints."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/cart_numerics_campaign_20261222"
FIG=OUT/"provisional_figures"
FIG.mkdir(exist_ok=True)
COLORS={"CaRT":"#0072B2","CaRTplus":"#D55E00"}
LABELS={"CaRT":r"$\mathrm{CaRT}$",
        "CaRTplus":r"$\mathrm{CaRT}^{+}$"}
FORM={"S":(r"\mathrm{s}","-"),"O":(r"\mathrm{o}","--")}
def label(model,form):
    return LABELS[model][:-1]+"_{"+FORM[form][0]+"}$"
def main():
    records=[]
    for p in OUT.glob("forcing_*_v*.json"):
        try:records.append(json.loads(p.read_text()))
        except (OSError,ValueError):continue
    rows=[]
    for r in records:
        for name,v in r["rows"].items():
            rows.append(dict(case=r["case"],model=r["model"],trial=r["trial"],
                             resolution=r["resolution"],test=name,**v))
    if not rows:return
    keys=sorted(set().union(*(v.keys() for v in rows)))
    with (OUT/"Table_solver_results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.family":"serif","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    for i,model in enumerate(COLORS):
        for j,res in enumerate((1,24,96)):
            a=ax[i,j]
            for solver,marker in (("rk2","o"),("rk23","s"),
                                  ("rk45","^"),("dop853","D")):
                subset=[v for v in rows if v["model"]==model and
                        v["resolution"]==res and v["trial"]==0 and
                        v.get("solver")==solver and v.get("status")=="ok"
                        and v.get("joint")==False and v["test"].startswith(solver)]
                points=[]
                for tol in sorted({v["rtol"] for v in subset},reverse=True):
                    group=[v for v in subset if v["rtol"]==tol and v.get("E_q",0)>0]
                    if group:points.append((np.median([v["seconds"] for v in group]),
                                            np.median([v["E_q"] for v in group])))
                if points:
                    x,y=np.array(points).T;a.loglog(x,y,marker=marker,ls="--",
                                    color=COLORS[model],label=solver,ms=4)
            a.set_title(LABELS[model]+" — "+{1:"Daily",24:"Hourly",96:"15-min"}[res])
            a.set_xlabel("Runtime (s)");a.set_ylabel(r"$\mathcal{E}_{q}$")
            if a.lines:a.legend(frameon=False,fontsize=8)
    fig.savefig(FIG/"Figure_1.pdf");plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
    for a,res in zip(ax,(1,24,96)):
        for model in COLORS:
            for form in FORM:
                subset=[v for v in rows if v["model"]==model and
                        v["resolution"]==res and v["test"].startswith("fd_") and
                        v.get("form")==form and v.get("status")=="ok"]
                points=[]
                for h in sorted({v["h"] for v in subset}):
                    vals=[v["E_J"] for v in subset if v["h"]==h and v["E_J"]>0]
                    if vals:points.append((h,np.median(vals)))
                if points:
                    x,y=np.array(points).T;a.loglog(x,y,color=COLORS[model],
                      ls=FORM[form][1],marker="o",ms=3,label=label(model,form))
        a.set_title({1:"Daily",24:"Hourly",96:"15-min"}[res])
        a.set_xlabel("Normalized perturbation");a.set_ylabel(r"$\mathcal{E}_{J}$")
        if a.lines:a.legend(frameon=False,fontsize=8)
    fig.savefig(FIG/"Figure_2.pdf");plt.close(fig)
    print("PROVISIONAL REPORT",len(records),"case records",len(rows),"rows",
          flush=True)
if __name__=="__main__":main()
