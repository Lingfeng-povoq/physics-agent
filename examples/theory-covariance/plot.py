"""Summarize separately covariance reweighting and changes to the predictions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verify import chi2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("arrays","study","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    st=json.loads(a.study.read_text())
    with np.load(a.arrays) as source:
        data=dict(source)
    a.output.mkdir(exist_ok=False)
    y=data["experimental"]
    c,s=(data[key] for key in ("c_exp","s_theory"))
    c2=c+s
    err=np.sqrt(c.diagonal())
    theory_sigma=np.sqrt(s.diagonal())
    first,second=(data[name+"_postfit"] for name in st["names"])
    t0=data["t0_prediction"]
    fig,(weights,shift,scores)=plt.subplots(3,1,figsize=(8.8,7.9),
        height_ratios=(1,1.35,1.15),layout="constrained")
    x=np.arange(len(y))
    markers=np.flatnonzero(data["dataset"][1:]!=data["dataset"][:-1])+.5
    weights.plot(x,100*theory_sigma/err,color="#355f89",lw=1.7)
    weights.set(ylabel=r"$100\sqrt{S_{ii}/C_{ii}}$",title="Published deuteron uncertainty relative to experimental uncertainty")
    base=first[0]
    for f,label,col in ((first,"Experimental fit","#24688a"),(second,"Theory-covariance fit","#b45434")):
        cv=(f[0]-base)/err
        sd=np.std(f[1:],axis=0,ddof=1)/err
        shift.plot(x,cv,color=col,label=label,lw=1.25)
        shift.fill_between(x,cv-sd,cv+sd,color=col,alpha=.2)
    shift.set(xlabel="Common cut-axis position (proton, then deuteron)",ylabel=r"Prediction shift / $\sqrt{C_{ii}}$",
              title="Postfit centres and member spread relative to the experimental fit centre")
    shift.legend(loc="best",ncol=2)
    for ax in (weights,shift):
        for mark in markers:
            ax.axvline(mark,color="#66767a",lw=.8,ls="--")
        ax.set_xlim(0,len(y)-1)
        ax.grid(axis="y",alpha=.2)
    evaluated=[[chi2(p-y,cov)/len(y) for cov in (c,c2)] for p in (t0,first[0],second[0])]
    heights=np.asarray(evaluated)
    gx=np.arange(3)
    scores.bar(gx-.18,heights[:,0],width=.35,color="#24688a",label=r"$C_\mathrm{exp}$")
    scores.bar(gx+.18,heights[:,1],width=.35,color="#b45434",label=r"$C_\mathrm{exp}+S$")
    scores.legend(loc="upper right")
    scores.set(xticks=gx,xticklabels=["Published t₀","Experimental fit","Theory-covariance fit"],
               ylabel=r"$\chi^2/N$",title="Fixed-matrix comparison using the same data centres")
    fig.savefig(a.output/"comparison.png",dpi=165)
    fig.savefig(a.output/"comparison.svg")
    with (a.output/"points.csv").open("x",newline="") as fd:
        writer=csv.writer(fd)
        writer.writerow(["group","dataset","point_id","data","t0","sigma_exp","sigma_theory",
                         "exp_central","theory_central","exp_replica_std","theory_replica_std"])
        writer.writerows(zip(data["group"],data["dataset"],data["point_id"],y,t0,err,theory_sigma,
                             first[0],second[0],np.std(first[1:],axis=0,ddof=1),
                             np.std(second[1:],axis=0,ddof=1),strict=True))
    with (a.output/"chi2.csv").open("x",newline="") as fd:
        writer=csv.writer(fd)
        writer.writerow(["fit","published_member","subset","points","chi2_exp_per_point","chi2_total_per_point"])
        for name, pdfs in zip(["published_t0",*st["names"]],(t0[None],first,second),strict=True):
            for member,p in enumerate(pdfs):
                for key in ("all",*st["datasets"]):
                    mask=np.ones(len(y),dtype=bool) if key=="all" else data["dataset"]==key
                    scores_here=[chi2((p-y)[mask],m[np.ix_(mask,mask)])/mask.sum() for m in (c,c2)]
                    assert scores_here[1]<=scores_here[0]+2e-13
                    writer.writerow([name,member,key,mask.sum(),*scores_here])


if __name__=="__main__":
    main()
